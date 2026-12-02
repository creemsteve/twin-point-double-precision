from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .config import MoEConfig, Precision
from .ops import FloatArray, Weight, linear_forward, matmul, silu_and_grad, softmax_forward, swiglu_forward
from .quantization import PackedInt4, store_weight


class SwiGLUFFN:
    """SwiGLU Feed-Forward Network using the configured precision."""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        init_std: float,
        rng: np.random.Generator,
        dtype: np.dtype | type = np.float64,
        *,
        precision: Precision = "fp64",
        _init_weights: bool = True,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        def weight(rows: int, columns: int) -> Weight:
            if not _init_weights:
                if precision == "int4":
                    return PackedInt4((rows, columns))
                return np.empty((rows, columns), dtype=dtype)
            values = rng.normal(0.0, init_std, (rows, columns)).astype(dtype)
            return store_weight(values, precision)

        if precision == "int4":
            self._w_gate_up: FloatArray | None = None
            self.w_gate = weight(intermediate_dim, hidden_dim)
            self.w_up = weight(intermediate_dim, hidden_dim)
        else:
            # Back w_gate and w_up as C-contiguous axis-0 slice views of a single
            # contiguous _w_gate_up array so forward() computes both projections in one
            # GEMM while named_parameters() still exposes live writeable views.
            self._w_gate_up = np.empty((2 * intermediate_dim, hidden_dim), dtype=dtype)
            self.w_gate = self._w_gate_up[:intermediate_dim]
            self.w_up = self._w_gate_up[intermediate_dim:]
            if _init_weights:
                # Preserve exact RNG sampling order: w_gate then w_up.
                self.w_gate[...] = store_weight(
                    rng.normal(0.0, init_std, (intermediate_dim, hidden_dim)).astype(dtype),
                    precision,
                )
                self.w_up[...] = store_weight(
                    rng.normal(0.0, init_std, (intermediate_dim, hidden_dim)).astype(dtype),
                    precision,
                )
        self.w_down = weight(hidden_dim, intermediate_dim)

    def parameters(self) -> dict[str, Weight]:
        return {
            "w_gate": self.w_gate,
            "w_up": self.w_up,
            "w_down": self.w_down,
        }

    def forward(
        self,
        x: FloatArray,
        return_state: bool = False,
    ) -> tuple[FloatArray, dict[str, Any] | None]:
        if self._w_gate_up is not None:
            gate_up = linear_forward(x, self._w_gate_up)
            gate = gate_up[..., : self.intermediate_dim]
            up = gate_up[..., self.intermediate_dim :]
        else:
            gate = linear_forward(x, self.w_gate)
            up = linear_forward(x, self.w_up)
        act = swiglu_forward(gate, up)
        out = linear_forward(act, self.w_down)
        if not return_state:
            return out, None
        # Recompute act_2d from gate and up in backward to avoid retaining act in state.
        return out, {"x": x, "gate": gate, "up": up}

    def backward(
        self,
        d_out: FloatArray,
        state: dict[str, Any],
    ) -> tuple[FloatArray, dict[str, FloatArray]]:
        x: FloatArray = state["x"]
        gate: FloatArray = state["gate"]
        up: FloatArray = state["up"]

        orig_shape = x.shape
        x_2d = x.reshape(-1, self.hidden_dim)
        gate_2d = gate.reshape(-1, self.intermediate_dim)
        up_2d = up.reshape(-1, self.intermediate_dim)
        d_out_2d = d_out.reshape(-1, self.hidden_dim)

        silu_g, d_silu_g = silu_and_grad(gate_2d)
        act_2d = silu_g * up_2d
        d_w_down = matmul(d_out_2d.T, act_2d)
        d_act = matmul(d_out_2d, self.w_down)

        d_up = d_act * silu_g
        d_gate = d_act * up_2d * d_silu_g

        d_w_gate = matmul(d_gate.T, x_2d)
        d_w_up = matmul(d_up.T, x_2d)
        d_x = (matmul(d_gate, self.w_gate) + matmul(d_up, self.w_up)).reshape(
            orig_shape
        )

        return d_x, {
            "w_gate": d_w_gate,
            "w_up": d_w_up,
            "w_down": d_w_down,
        }


@dataclass
class MoEForwardStats:
    aux_loss: float
    z_loss: float
    expert_counts: NDArray[np.int64]
    mean_router_entropy: float
    dropped_tokens: int


class FP64MoELayer:
    """Sparse Mixture-of-Experts FFN with Top-K routing, shared experts, and auxiliary losses."""

    def __init__(
        self,
        hidden_dim: int,
        moe_config: MoEConfig,
        init_std: float,
        rng: np.random.Generator,
        dtype: np.dtype | type = np.float64,
        *,
        precision: Precision = "fp64",
        _init_weights: bool = True,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.config = moe_config
        self.num_experts = moe_config.num_experts
        self.top_k = moe_config.num_experts_per_tok

        if not _init_weights:
            self.router_w: Weight = (
                PackedInt4((self.num_experts, hidden_dim))
                if precision == "int4"
                else np.empty((self.num_experts, hidden_dim), dtype=dtype)
            )
        else:
            router = rng.normal(0.0, init_std, (self.num_experts, hidden_dim)).astype(dtype)
            self.router_w = store_weight(router, precision)
        self.experts = [
            SwiGLUFFN(
                hidden_dim, moe_config.expert_hidden_dim, init_std, rng,
                dtype=dtype, precision=precision, _init_weights=_init_weights,
            )
            for _ in range(self.num_experts)
        ]
        shared_dim = moe_config.shared_expert_hidden_dim or moe_config.expert_hidden_dim
        self.shared_experts = [
            SwiGLUFFN(
                hidden_dim, shared_dim, init_std, rng,
                dtype=dtype, precision=precision, _init_weights=_init_weights,
            )
            for _ in range(moe_config.num_shared_experts)
        ]

    def parameters(self) -> dict[str, Weight]:
        params: dict[str, Weight] = {"router_w": self.router_w}
        for idx, exp in enumerate(self.experts):
            for k, v in exp.parameters().items():
                params[f"experts.{idx}.{k}"] = v
        for idx, sexp in enumerate(self.shared_experts):
            for k, v in sexp.parameters().items():
                params[f"shared_experts.{idx}.{k}"] = v
        return params

    def forward(
        self,
        x: FloatArray,
        training: bool = False,
        rng: np.random.Generator | None = None,
        return_state: bool = False,
    ) -> tuple[FloatArray, MoEForwardStats, dict[str, Any] | None]:
        bsz, seq_len, dim = x.shape
        n_tokens = bsz * seq_len
        x_2d = np.ascontiguousarray(x.reshape(n_tokens, dim))

        router_logits = linear_forward(x_2d, self.router_w)
        router_noise: FloatArray | None = None
        if training and self.config.router_jitter_noise > 0.0 and rng is not None:
            noise = rng.uniform(
                1.0 - self.config.router_jitter_noise,
                1.0 + self.config.router_jitter_noise,
                size=router_logits.shape,
            )
            router_noise = noise.astype(router_logits.dtype, copy=False)
            router_logits = router_logits * router_noise

        router_probs = softmax_forward(router_logits)  # [N, E]
        compute_dtype = router_probs.dtype
        prob_floor = max(1e-300, np.finfo(compute_dtype).tiny)

        if training or return_state:
            # Reuse router_probs with max_l to compute log-sum-exp without a second exp pass:
            # at the max logit m, p_max = exp(0) / Z = 1 / Z, so lse = m - log(p_max).
            max_l = np.max(router_logits, axis=-1)
            lse = max_l - np.log(np.max(router_probs, axis=-1))
            z_loss = float(np.mean(lse * lse))

            # Mean router entropy diagnostic
            log_probs = np.log(np.maximum(router_probs, prob_floor))
            entropy = -np.sum(router_probs * log_probs, axis=-1)
            mean_entropy = float(np.mean(entropy))
        else:
            # Inference without backward state skips z-loss and entropy reductions.
            lse = None
            z_loss = 0.0
            mean_entropy = 0.0

        # Allocate accumulators in compute_dtype (router_probs.dtype) so float16
        # direct inputs do not raise UFuncTypeError against float32 expert outputs.
        out_2d = np.zeros((n_tokens, dim), dtype=compute_dtype)
        expert_counts = np.zeros((self.num_experts,), dtype=np.int64)
        dropped_tokens = 0
        expert_states: dict[int, tuple[NDArray[np.int64], NDArray[np.int64], FloatArray, dict[str, Any] | None]] = {}

        if n_tokens == 1:
            # Fast path for single-token decoding: each expert can be selected at most
            # once and capacity >= 1, so skip argsort/bincount/cumsum/divmod overhead.
            if self.top_k == 1:
                # np.argmax returns the first (lowest) index on ties, matching stable argsort.
                topk_1d = np.array([int(np.argmax(router_probs[0]))], dtype=np.int64)
            else:
                topk_1d = np.argsort(-router_probs[0], kind="stable")[: self.top_k]
            topk_idx = topk_1d[None, :]
            topk_probs = router_probs[:, topk_1d]
            topk_sums = np.sum(topk_probs, axis=-1, keepdims=True)
            if self.config.norm_topk_prob:
                topk_weights = topk_probs / np.maximum(topk_sums, prob_floor)
            else:
                topk_weights = topk_probs
            tok0 = np.zeros((1,), dtype=np.int64) if return_state else None
            # Iterate in ascending expert order to match the batched accumulation order.
            for slot_pos, e_idx in sorted(enumerate(topk_1d.tolist()), key=lambda pair: pair[1]):
                expert_counts[e_idx] = 1
                y_e, st_e = self.experts[e_idx].forward(x_2d, return_state=return_state)
                w_e = topk_weights[:, slot_pos : slot_pos + 1]
                if return_state:
                    out_2d += y_e * w_e
                    assert tok0 is not None
                    expert_states[e_idx] = (
                        tok0,
                        np.full((1,), slot_pos, dtype=np.int64),
                        y_e,
                        st_e,
                    )
                else:
                    y_e *= w_e
                    out_2d += y_e
        else:
            # Top-K routing indices (deterministic tie-breaking via stable negative argsort)
            if self.top_k == 1:
                # np.argmax returns the lowest index on ties, matching stable negative argsort.
                topk_idx = np.argmax(router_probs, axis=-1)[:, None]
            else:
                topk_idx = np.argsort(-router_probs, axis=-1, kind="stable")[:, : self.top_k]
            topk_probs = np.take_along_axis(router_probs, topk_idx, axis=-1)  # [N, K]
            topk_sums = np.sum(topk_probs, axis=-1, keepdims=True)
            if self.config.norm_topk_prob:
                topk_weights = topk_probs / np.maximum(topk_sums, prob_floor)
            else:
                topk_weights = topk_probs

            # Optional capacity factor enforcement
            capacity: int | None = None
            if self.config.capacity_factor is not None:
                capacity = max(
                    1,
                    int(
                        np.ceil(
                            self.config.capacity_factor * n_tokens * self.top_k / self.num_experts
                        )
                    ),
                )

            # Group the assignments once. A stable sort keeps token/slot order, including
            # when capacity trimming encounters several assignments with equal weight.
            flat_experts = topk_idx.ravel()
            assignments = np.argsort(flat_experts, kind="stable")
            ends = np.cumsum(np.bincount(flat_experts, minlength=self.num_experts))
            starts = np.concatenate(([0], ends[:-1]))
            for e_idx in np.flatnonzero(ends > starts):
                tok_positions, slot_positions = np.divmod(
                    assignments[starts[e_idx]:ends[e_idx]], self.top_k
                )
                if capacity is not None and tok_positions.size > capacity:
                    # Keep highest-weight tokens up to capacity
                    w_cand = topk_weights[tok_positions, slot_positions]
                    keep = np.argsort(-w_cand, kind="stable")[:capacity]
                    dropped_tokens += int(tok_positions.size - capacity)
                    tok_positions = tok_positions[keep]
                    slot_positions = slot_positions[keep]

                expert_counts[e_idx] = tok_positions.size
                # Fancy indexing already produces a fresh C-contiguous array of x.dtype.
                inp_e = x_2d[tok_positions]
                y_e, st_e = self.experts[e_idx].forward(inp_e, return_state=return_state)
                w_e = topk_weights[tok_positions, slot_positions][:, None]
                # A token can select this expert only once, so buffered indexing is safe.
                if return_state:
                    out_2d[tok_positions] += y_e * w_e
                    expert_states[e_idx] = (tok_positions, slot_positions, y_e, st_e)
                else:
                    # Scale in-place during inference to avoid per-expert temporary buffers.
                    y_e *= w_e
                    out_2d[tok_positions] += y_e

        shared_states: list[dict[str, Any]] = []
        for sexp in self.shared_experts:
            y_s, st_s = sexp.forward(x_2d, return_state=return_state)
            out_2d += y_s
            if return_state and st_s is not None:
                shared_states.append(st_s)

        if training or return_state:
            # Load-balancing auxiliary loss: E * sum_e (f_e * P_e)
            total_assignments = max(1, int(np.sum(expert_counts)))
            f_e = expert_counts.astype(compute_dtype) / compute_dtype.type(total_assignments)
            p_e = np.mean(router_probs, axis=0)
            aux_loss = float(self.num_experts * np.sum(f_e * p_e))
        else:
            # Inference without backward state skips auxiliary loss reductions.
            f_e = None
            aux_loss = 0.0

        stats = MoEForwardStats(
            aux_loss=aux_loss,
            z_loss=z_loss,
            expert_counts=expert_counts,
            mean_router_entropy=mean_entropy,
            dropped_tokens=dropped_tokens,
        )

        if not return_state:
            return out_2d.reshape(bsz, seq_len, dim), stats, None

        state = {
            "orig_shape": (bsz, seq_len, dim),
            "x_2d": x_2d,
            "router_noise": router_noise,
            "router_probs": router_probs,
            "topk_idx": topk_idx,
            "topk_sums": topk_sums,
            "topk_weights": topk_weights,
            "lse": lse,
            "f_e": f_e,
            "expert_states": expert_states,
            "shared_states": shared_states,
        }
        return out_2d.reshape(bsz, seq_len, dim), stats, state

    def backward(
        self,
        d_out: FloatArray,
        state: dict[str, Any],
        include_aux_loss: bool = True,
    ) -> tuple[FloatArray, dict[str, FloatArray]]:
        orig_shape = state["orig_shape"]
        x_2d: FloatArray = state["x_2d"]
        router_probs: FloatArray = state["router_probs"]
        topk_idx: NDArray[np.int64] = state["topk_idx"]
        topk_sums: FloatArray = state["topk_sums"]
        topk_weights: FloatArray = state["topk_weights"]
        lse: FloatArray = state["lse"]
        f_e: FloatArray = state["f_e"]
        expert_states: dict[int, tuple[NDArray[np.int64], NDArray[np.int64], FloatArray, dict[str, Any]]] = state["expert_states"]
        shared_states: list[dict[str, Any]] = state["shared_states"]

        compute_dtype = router_probs.dtype
        prob_floor = max(1e-300, np.finfo(compute_dtype).tiny)
        n_tokens, dim = x_2d.shape
        d_out_2d = d_out.reshape(n_tokens, dim)
        d_x_2d = np.zeros(x_2d.shape, dtype=compute_dtype)
        grads: dict[str, FloatArray] = {}

        # 1. Shared experts backward
        for idx, sexp in enumerate(self.shared_experts):
            d_xs, g_s = sexp.backward(d_out_2d, shared_states[idx])
            d_x_2d += d_xs
            for k, v in g_s.items():
                grads[f"shared_experts.{idx}.{k}"] = v

        # 2. Routed experts backward + upstream gradients for gating weights
        d_topk_weights = np.zeros_like(topk_weights)
        for e_idx, exp in enumerate(self.experts):
            if e_idx not in expert_states:
                for k, p in exp.parameters().items():
                    # Packed expert weights expose their logical shape through the wrapper.
                    grads[f"experts.{e_idx}.{k}"] = np.zeros(p.shape, dtype=compute_dtype)
                continue
            tok_pos, slot_pos, y_e, st_e = expert_states[e_idx]
            d_out_tok = d_out_2d[tok_pos]
            w_e = topk_weights[tok_pos, slot_pos][:, None]

            # dL / dw_e = sum(d_out_tok * y_e, axis=-1)
            d_topk_weights[tok_pos, slot_pos] += np.sum(d_out_tok * y_e, axis=-1)

            d_ye = d_out_tok * w_e
            d_xe, g_e = exp.backward(d_ye, st_e)
            # As in forward, token positions are unique within this expert.
            d_x_2d[tok_pos] += d_xe
            for k, v in g_e.items():
                grads[f"experts.{e_idx}.{k}"] = v

        # 3. Gradient through top-k weight normalization -> router_probs
        d_router_probs = np.zeros_like(router_probs)
        if self.config.norm_topk_prob:
            dot_gw = np.sum(d_topk_weights * topk_weights, axis=-1, keepdims=True)
            d_topk_probs = (d_topk_weights - dot_gw) / np.maximum(topk_sums, prob_floor)
        else:
            d_topk_probs = d_topk_weights

        np.put_along_axis(d_router_probs, topk_idx, d_topk_probs, axis=-1)

        if include_aux_loss and self.config.aux_loss_coef > 0.0:
            # L_aux = coef * E * sum_e f_e * mean_n(p_{n,e})
            d_router_probs += (
                self.config.aux_loss_coef * float(self.num_experts) / float(n_tokens)
            ) * f_e[None, :]

        # 4. Softmax backward -> router_logits
        dot_pr = np.sum(d_router_probs * router_probs, axis=-1, keepdims=True)
        d_router_logits = router_probs * (d_router_probs - dot_pr)

        if include_aux_loss and self.config.router_z_loss_coef > 0.0:
            # L_z = coef * mean_n(lse_n^2) => dL_z/dz_{n,e} = coef * (2*lse_n / N) * p_{n,e}
            d_router_logits += (
                self.config.router_z_loss_coef * (2.0 * lse[:, None]) / float(n_tokens)
            ) * router_probs

        router_noise: FloatArray | None = state.get("router_noise")
        if router_noise is not None:
            # Propagate gradient through multiplicative router jitter noise.
            d_router_logits = d_router_logits * router_noise

        grads["router_w"] = matmul(d_router_logits.T, x_2d)
        d_x_2d += matmul(d_router_logits, self.router_w)
        return d_x_2d.reshape(orig_shape), grads
