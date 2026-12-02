"""Optional device-resident training for FP32 models (single-GPU, multi-GPU, and DDP)."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import math
from weakref import finalize

import numpy as np
import torch
from torch import Tensor
import torch.distributed as dist
from torch.nn import functional as F

from .config import MoEConfig
from .model import FP64MoETransformer
from .train import TrainStepResult


TokenBatch = np.ndarray | Tensor


def _detect_sdpa_enable_gqa() -> bool:
    """Probe whether PyTorch's scaled_dot_product_attention accepts enable_gqa."""
    try:
        probe = torch.empty((1, 1, 1, 1), dtype=torch.float32)
        F.scaled_dot_product_attention(probe, probe, probe, is_causal=True, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_SUPPORTS_ENABLE_GQA = _detect_sdpa_enable_gqa()


def _parse_single_device(token: str | int | torch.device) -> torch.device:
    if isinstance(token, torch.device):
        return token
    if isinstance(token, int):
        if token < 0:
            raise ValueError(f"Device index must be non-negative, got {token}")
        return torch.device(f"cuda:{token}")
    cleaned = token.strip()
    if not cleaned:
        raise ValueError("Device specification must not be empty")
    if cleaned.isdigit():
        return torch.device(f"cuda:{int(cleaned)}")
    return torch.device(cleaned)


def resolve_torch_devices(
    device: str | int | torch.device | Sequence[str | int | torch.device],
) -> tuple[torch.device, ...]:
    """Resolve a single device, comma-separated list, 'auto', or sequence into torch.device objects."""
    if isinstance(device, (torch.device, int)):
        resolved = (_parse_single_device(device),)
    elif isinstance(device, str):
        cleaned = device.strip()
        if not cleaned:
            raise ValueError("Device specification must not be empty")
        if cleaned.lower() == "auto":
            count = torch.cuda.device_count() if torch.cuda.is_available() else 0
            resolved = (
                tuple(torch.device(f"cuda:{i}") for i in range(count))
                if count > 0
                else (torch.device("cpu"),)
            )
        elif "," in cleaned:
            parts = [part.strip() for part in cleaned.split(",")]
            if any(not part for part in parts):
                raise ValueError(f"Invalid device list: {device!r}")
            resolved = tuple(_parse_single_device(part) for part in parts)
        else:
            resolved = (_parse_single_device(cleaned),)
    else:
        items = list(device)
        if not items:
            raise ValueError("Device sequence must not be empty")
        resolved = tuple(_parse_single_device(item) for item in items)

    cuda_indices = [d.index if d.index is not None else 0 for d in resolved if d.type == "cuda"]
    if len(cuda_indices) != len(set(cuda_indices)):
        raise ValueError(f"Duplicate CUDA devices in {resolved}")
    return resolved


def _partition_batch(total: int, parts: int) -> list[tuple[int, int]]:
    """Split `total` batch elements into balanced contiguous [start, end) slices."""
    base, rem = divmod(total, parts)
    ranges: list[tuple[int, int]] = []
    start = 0
    for idx in range(parts):
        step = base + (1 if idx < rem else 0)
        if step > 0:
            ranges.append((start, start + step))
        start += step
    return ranges


def _shutdown_pool(pool: ThreadPoolExecutor | None) -> None:
    if pool is not None:
        pool.shutdown(wait=False)


@dataclass
class _DeviceReplica:
    """Model parameter buffers and rotary tables resident on one PyTorch device."""

    device: torch.device
    weights: Tensor
    parameters: dict[str, Tensor]
    cos: Tensor
    sin: Tensor


class FP32DeviceTrainer:
    """Train a NumPy model on one or more PyTorch devices and copy weights back on request."""

    def __init__(
        self,
        model: FP64MoETransformer,
        *,
        lr: float,
        device: str | int | torch.device | Sequence[str | int | torch.device] = "cuda:0",
        devices: str | Sequence[str | int | torch.device] | None = None,
        distributed: bool | None = None,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-12,
        # Preserve weight_decay=0.0 default for compatibility with test_torch_training.py.
        weight_decay: float = 0.0,
        max_grad_norm: float | None = 1.0,
        compensated_update: bool = True,
    ) -> None:
        if model.config.precision != "fp32":
            raise ValueError("Device-resident training requires an FP32 model")
        lr_f = float(lr)
        beta1_f, beta2_f = float(betas[0]), float(betas[1])
        eps_f = float(eps)
        wd_f = float(weight_decay)
        if not math.isfinite(lr_f) or lr_f < 0.0:
            raise ValueError(f"lr must be finite and >= 0.0, got {lr}")
        if not (0.0 <= beta1_f < 1.0):
            raise ValueError(f"beta1 must be in [0.0, 1.0), got {betas[0]}")
        if not (0.0 <= beta2_f < 1.0):
            raise ValueError(f"beta2 must be in [0.0, 1.0), got {betas[1]}")
        if not math.isfinite(eps_f) or eps_f <= 0.0:
            raise ValueError(f"eps must be finite and > 0.0, got {eps}")
        if not math.isfinite(wd_f) or wd_f < 0.0:
            raise ValueError(f"weight_decay must be finite and >= 0.0, got {weight_decay}")
        if max_grad_norm is not None:
            mgn_f = float(max_grad_norm)
            if not math.isfinite(mgn_f) or mgn_f < 0.0:
                raise ValueError(f"max_grad_norm must be None or finite >= 0.0, got {max_grad_norm}")
            max_grad_norm = mgn_f

        resolved_devices = resolve_torch_devices(device if devices is None else devices)
        if len(resolved_devices) > 1 and distributed is True:
            raise ValueError("Cannot combine multi-device data parallelism with distributed=True on one rank")
        dist_active = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        if distributed is True and not dist_active:
            raise RuntimeError("distributed=True requires an initialized torch.distributed process group with world_size > 1")
        use_distributed = bool(dist_active if distributed is None and len(resolved_devices) == 1 else distributed)

        self.model = model
        self.devices: tuple[torch.device, ...] = resolved_devices
        self.device: torch.device = resolved_devices[0]
        self.distributed: bool = use_distributed
        self.lr = lr_f
        self.beta1, self.beta2 = beta1_f, beta2_f
        self.eps = eps_f
        self.weight_decay = wd_f
        self.max_grad_norm = max_grad_norm
        self.compensated_update = compensated_update
        self._step_count = torch.zeros((), dtype=torch.long, device=self.device)

        # Stack each expert bank by projection for batched GEMMs. All leaf
        # tensors share one flat allocation so AdamW can update them together.
        params = model.named_parameters()
        groups: dict[str, list[str]] = {}
        for name in params:
            group = name
            if ".ffn.experts." in name or ".ffn.shared_experts." in name:
                bank, _, projection = name.rsplit(".", 2)
                group = f"{bank}.{projection}"
            groups.setdefault(group, []).append(name)
        self._parameter_order = [name for names in groups.values() for name in names]
        flat = np.concatenate([params[name].ravel() for name in self._parameter_order])
        host_weights = torch.from_numpy(flat)
        host_cos = torch.as_tensor(model.cos_tab)
        host_sin = torch.as_tensor(model.sin_tab)

        # Allocate parameter replicas on every target device; optimizer state stays on primary.
        self._replicas: tuple[_DeviceReplica, ...] = tuple(
            self._build_replica(dev, host_weights, host_cos, host_sin, groups, params)
            for dev in resolved_devices
        )
        primary = self._replicas[0]
        self._cos = primary.cos
        self._sin = primary.sin
        self._weights = primary.weights
        self._parameters = primary.parameters
        self._moment = torch.zeros_like(self._weights)
        self._variance = torch.zeros_like(self._weights)
        # Only allocate compensation buffer when compensated updates are enabled.
        self._residual = torch.zeros_like(self._weights) if compensated_update else None
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=len(self._replicas), thread_name_prefix="fp32-ddp")
            if len(self._replicas) > 1
            else None
        )
        self._pool_cleanup = finalize(self, _shutdown_pool, self._pool)

    @staticmethod
    def _build_replica(
        dev: torch.device,
        host_weights: Tensor,
        host_cos: Tensor,
        host_sin: Tensor,
        groups: dict[str, list[str]],
        params: dict[str, np.ndarray],
    ) -> _DeviceReplica:
        weights = host_weights.to(dev).clone() if dev.type == "cpu" else host_weights.to(dev)
        parameters: dict[str, Tensor] = {}
        offset = 0
        for group, names in groups.items():
            first = params[names[0]]
            size = len(names) * first.size
            shape = first.shape if group == names[0] else (len(names), *first.shape)
            parameters[group] = weights[offset:offset + size].view(shape).requires_grad_()
            offset += size
        return _DeviceReplica(
            device=dev,
            weights=weights,
            parameters=parameters,
            cos=host_cos.to(dev),
            sin=host_sin.to(dev),
        )

    @property
    def step_count(self) -> int:
        return int(self._step_count.item())

    @property
    def world_size(self) -> int:
        """Total number of data-parallel workers across devices and distributed ranks."""
        if self.distributed:
            return dist.get_world_size()
        return len(self.devices)

    def close(self) -> None:
        """Shut down the multi-device worker thread pool if present."""
        pool = self._pool
        if pool is not None:
            self._pool = None
            pool.shutdown(wait=True)

    def copy_weights_to_host(self) -> None:
        """Refresh the original model for decoding and checkpoint export."""
        flat = self._weights.cpu().numpy()
        params = self.model.named_parameters()
        offset = 0
        for name in self._parameter_order:
            param = params[name]
            param[...] = flat[offset:offset + param.size].reshape(param.shape)
            offset += param.size

    def memory_allocated_by_device(self) -> dict[str, int]:
        """Return current PyTorch CUDA memory allocated on each configured CUDA device."""
        return {
            str(dev): int(torch.cuda.memory_allocated(dev))
            for dev in self.devices
            if dev.type == "cuda"
        }

    def peak_memory_allocated(self) -> int:
        """Return total peak PyTorch CUDA memory allocated across all configured CUDA devices."""
        return sum(
            int(torch.cuda.max_memory_allocated(dev))
            for dev in self.devices
            if dev.type == "cuda"
        )

    def reset_peak_memory_stats(self) -> None:
        """Reset PyTorch CUDA peak memory trackers on all configured CUDA devices."""
        for dev in self.devices:
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)

    def _attention_on(self, replica: _DeviceReplica, x: Tensor, prefix: str) -> Tensor:
        cfg = self.model.config
        batch, length, _ = x.shape
        cos = replica.cos[:length, None, :]
        sin = replica.sin[:length, None, :]
        projections = []
        for name, heads in (("wq", cfg.num_heads), ("wk", cfg.num_kv_heads), ("wv", cfg.num_kv_heads)):
            projected = F.linear(x, replica.parameters[f"{prefix}.{name}"]).view(batch, length, heads, cfg.head_dim)
            if name != "wv":
                lo, hi = projected.chunk(2, dim=-1)
                projected = torch.cat((lo * cos - hi * sin, hi * cos + lo * sin), dim=-1)
            projections.append(projected.transpose(1, 2))
        q, k, v = projections
        if cfg.num_kv_groups == 1:
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif _SDPA_SUPPORTS_ENABLE_GQA:
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            k = k.repeat_interleave(cfg.num_kv_groups, dim=1)
            v = v.repeat_interleave(cfg.num_kv_groups, dim=1)
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        # An explicit head dimension can make the attention width differ from hidden_dim.
        attended = attended.transpose(1, 2).reshape(batch, length, cfg.num_heads * cfg.head_dim)
        return F.linear(attended, replica.parameters[f"{prefix}.wo"])

    def _attention(self, x: Tensor, prefix: str) -> Tensor:
        return self._attention_on(self._replicas[0], x, prefix)

    def _swiglu_on(self, replica: _DeviceReplica, x: Tensor, prefix: str) -> Tensor:
        gate = F.silu(x @ replica.parameters[f"{prefix}.w_gate"].transpose(-1, -2))
        up = x @ replica.parameters[f"{prefix}.w_up"].transpose(-1, -2)
        return (gate * up) @ replica.parameters[f"{prefix}.w_down"].transpose(-1, -2)

    def _swiglu(self, x: Tensor, prefix: str) -> Tensor:
        return self._swiglu_on(self._replicas[0], x, prefix)

    def _moe_on(
        self,
        replica: _DeviceReplica,
        x: Tensor,
        prefix: str,
        cfg: MoEConfig,
        *,
        training: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        tokens = x.flatten(0, 1)
        logits = F.linear(tokens, replica.parameters[f"{prefix}.router_w"])
        if training and cfg.router_jitter_noise > 0.0:
            # Apply multiplicative router jitter only during training steps.
            noise = torch.empty_like(logits).uniform_(
                1.0 - cfg.router_jitter_noise,
                1.0 + cfg.router_jitter_noise,
            )
            logits = logits * noise
        probs = logits.softmax(dim=-1)
        # Stable ordering gives probability ties to lower expert IDs, as on the CPU.
        top_ids = probs.argsort(dim=-1, descending=True, stable=True)[:, :cfg.num_experts_per_tok]
        top_weights = probs.gather(-1, top_ids)
        if cfg.norm_topk_prob:
            top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(x.dtype).tiny)

        experts = top_ids.flatten()
        weights = top_weights.flatten()
        capacity = None
        if cfg.capacity_factor is not None:
            limit = max(1, math.ceil(
                cfg.capacity_factor * tokens.shape[0] * cfg.num_experts_per_tok / cfg.num_experts
            ))
            # A token can select an expert once, so a larger capacity cannot bind.
            if limit < tokens.shape[0]:
                capacity = limit
        if capacity is None:
            # Stable grouping needs only the expert IDs when no assignments are dropped.
            assignments = experts.argsort(stable=True)
        else:
            # Sort by weight first so grouping retains the highest-weight assignments.
            order = weights.argsort(descending=True, stable=True)
            assignments = order[experts[order].argsort(stable=True)]
        expert_ids = experts[assignments]
        counts = expert_ids.new_zeros(cfg.num_experts).index_add_(0, expert_ids, torch.ones_like(expert_ids))
        starts = counts.cumsum(0) - counts
        slots = torch.arange(expert_ids.numel(), device=x.device) - starts[expert_ids]
        if capacity is None:
            # Each token can select an expert at most once, so counts <= tokens.shape[0].
            # On CPU, read counts.max() to shrink padding; on CUDA, pad to tokens.shape[0]
            # to avoid a per-layer GPU-CPU sync stall from int(counts.max()).
            width = (
                tokens.shape[0]
                if x.is_cuda or cfg.num_experts_per_tok == cfg.num_experts
                else int(counts.max())
            )
            rows = expert_ids * width + slots
            token_ids = assignments // cfg.num_experts_per_tok
            packed = tokens.new_zeros((cfg.num_experts * width, tokens.shape[-1]))
            packed = packed.index_copy_(0, rows, tokens[token_ids]).view(cfg.num_experts, width, -1)
            expert_out = self._swiglu_on(replica, packed, f"{prefix}.experts").flatten(0, 1)[rows]
            routed = tokens.new_zeros(tokens.shape).index_add_(0, token_ids, expert_out * weights[assignments, None])
        else:
            # Capacity defines a fixed packing width. Gather from each expert's
            # sorted candidates and mask unused slots, avoiding CUDA shape reads.
            width = capacity
            counts = counts.clamp_max(width)
            slot_ids = torch.arange(width, device=x.device)
            positions = (starts[:, None] + slot_ids).clamp_max(assignments.numel() - 1)
            kept_assignments = assignments[positions]
            packed = tokens[kept_assignments // cfg.num_experts_per_tok]
            packed = packed.masked_fill((slot_ids >= counts[:, None]).unsqueeze(-1), 0.0)
            expert_out = self._swiglu_on(replica, packed, f"{prefix}.experts")

            # Restore per-token route order. Dropped assignments contribute no
            # gradient, and all destinations in the scatter are unique.
            votes = expert_out[expert_ids, slots.clamp_max(width - 1)] * weights[assignments, None]
            votes = votes.masked_fill((slots >= width).unsqueeze(-1), 0.0)
            ordered = torch.empty_like(votes).index_copy_(0, assignments, votes)
            routed = ordered.reshape(tokens.shape[0], cfg.num_experts_per_tok, tokens.shape[-1]).sum(dim=1)
        if cfg.num_shared_experts:
            shared = self._swiglu_on(
                replica, tokens.expand(cfg.num_shared_experts, -1, -1), f"{prefix}.shared_experts"
            )
            routed = routed + shared.sum(dim=0)

        fraction = counts.to(x.dtype) / counts.sum().clamp_min(1)
        aux = cfg.num_experts * (fraction * probs.mean(dim=0)).sum()
        z_loss = logits.logsumexp(dim=-1).square().mean()
        return routed.view_as(x), aux, z_loss

    def _moe(
        self,
        x: Tensor,
        prefix: str,
        cfg: MoEConfig,
        *,
        training: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return self._moe_on(self._replicas[0], x, prefix, cfg, training=training)

    def _forward_on(self, replica: _DeviceReplica, ids: Tensor, *, training: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        cfg = self.model.config
        embedding = replica.parameters["embed_tokens"]
        x = F.embedding(ids, embedding)
        aux = x.new_zeros(())
        z_loss = x.new_zeros(())
        for index in range(cfg.num_layers):
            prefix = f"blocks.{index}"
            normed = F.rms_norm(x, (cfg.hidden_dim,), replica.parameters[f"{prefix}.norm1_w"], cfg.rms_norm_eps)
            x = x + self._attention_on(replica, normed, f"{prefix}.attn")
            normed = F.rms_norm(x, (cfg.hidden_dim,), replica.parameters[f"{prefix}.norm2_w"], cfg.rms_norm_eps)
            if cfg.moe is None:
                x = x + self._swiglu_on(replica, normed, f"{prefix}.ffn")
            else:
                out, layer_aux, layer_z = self._moe_on(replica, normed, f"{prefix}.ffn", cfg.moe, training=training)
                x = x + out
                aux = aux + layer_aux
                z_loss = z_loss + layer_z
        x = F.rms_norm(x, (cfg.hidden_dim,), replica.parameters["norm_f_w"], cfg.rms_norm_eps)
        head = embedding if cfg.tie_word_embeddings else replica.parameters["lm_head_w"]
        return F.linear(x, head), aux, z_loss

    def _forward(self, ids: Tensor, *, training: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        return self._forward_on(self._replicas[0], ids, training=training)

    def _validate_batch(
        self, inputs: TokenBatch, targets: TokenBatch, *, target_device: torch.device | None
    ) -> tuple[np.ndarray | Tensor, np.ndarray | Tensor, bool]:
        """Validate token batch shapes and bounds; move to `target_device` when given."""
        vocab_size = self.model.config.vocab_size
        host_checked = isinstance(inputs, np.ndarray) and isinstance(targets, np.ndarray)
        if host_checked:
            # Validate NumPy batches on host before device transfer to avoid extra GPU syncs.
            ids_np = np.asarray(inputs, dtype=np.int64)
            if ids_np.ndim == 1:
                ids_np = ids_np[None, :]
            if ids_np.ndim != 2 or ids_np.size == 0 or ids_np.shape[1] > self.model.config.max_seq_len:
                raise ValueError("Inputs must contain nonempty sequences within the model context length")
            tgt_np = np.asarray(targets, dtype=np.int64)
            if tgt_np.ndim == 1:
                tgt_np = tgt_np[None, :]
            if tgt_np.shape != ids_np.shape:
                raise ValueError("Inputs and targets must have the same shape and same number of tokens")
            if np.any((ids_np < 0) | (ids_np >= vocab_size)):
                raise ValueError(f"Token IDs must be in [0, {vocab_size})")
            if np.any(tgt_np >= vocab_size):
                raise ValueError(f"Target token IDs must be < {vocab_size}")
            if target_device is None:
                return ids_np, tgt_np, True
            return (
                torch.as_tensor(ids_np, dtype=torch.long, device=target_device),
                torch.as_tensor(tgt_np, dtype=torch.long, device=target_device),
                True,
            )

        ids = torch.as_tensor(inputs, dtype=torch.long, device=target_device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2 or ids.numel() == 0 or ids.shape[1] > self.model.config.max_seq_len:
            raise ValueError("Inputs must contain nonempty sequences within the model context length")
        target_tensor = torch.as_tensor(targets, dtype=torch.long, device=ids.device if target_device is None else target_device)
        if target_tensor.ndim == 1:
            target_tensor = target_tensor.unsqueeze(0)
        if target_tensor.shape != ids.shape:
            raise ValueError("Inputs and targets must have the same shape and same number of tokens")
        bad_ids, bad_tgts = torch.stack((
            torch.any((ids < 0) | (ids >= vocab_size)),
            torch.any(target_tensor >= vocab_size),
        )).tolist()
        if bad_ids:
            raise ValueError(f"Token IDs must be in [0, {vocab_size})")
        if bad_tgts:
            raise ValueError(f"Target token IDs must be < {vocab_size}")
        return ids, target_tensor, False

    def _loss_components_on(
        self,
        replica: _DeviceReplica,
        ids: Tensor,
        target_tensor: Tensor,
        *,
        training: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        labels = target_tensor.reshape(-1)
        # Keep the configured FP32 math even when a caller uses outer autocast.
        with torch.autocast(replica.device.type, enabled=False):
            logits, aux, z_loss = self._forward_on(replica, ids, training=training)
            valid = labels >= 0
            labels = labels.masked_fill(~valid, -100)
            ce_sum = F.cross_entropy(logits.flatten(0, 1), labels, reduction="sum")
        return ce_sum, valid.sum(), aux, z_loss

    def _loss(
        self,
        inputs: TokenBatch,
        targets: TokenBatch,
        *,
        training: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        ids, target_tensor, _ = self._validate_batch(inputs, targets, target_device=self.device)
        assert isinstance(ids, Tensor) and isinstance(target_tensor, Tensor)
        ce_sum, valid_count, aux, z_loss = self._loss_components_on(
            self._replicas[0], ids, target_tensor, training=training
        )
        return ce_sum / valid_count.clamp_min(1), aux, z_loss

    def _reduce_gradients(self, shard_grads: list[Tensor], active_replicas: list[_DeviceReplica]) -> Tensor:
        if len(shard_grads) == 1:
            return shard_grads[0].to(self.device)
        if all(r.device.type == "cuda" for r in active_replicas):
            try:
                return torch.cuda.comm.reduce_add(
                    shard_grads, destination=self.device.index if self.device.index is not None else 0
                )
            except RuntimeError:
                pass
        reduced = shard_grads[0].to(self.device)
        for grad in shard_grads[1:]:
            reduced.add_(grad.to(self.device))
        return reduced

    def _broadcast_weights(self) -> None:
        if len(self._replicas) <= 1:
            return
        targets = [replica.weights for replica in self._replicas[1:]]
        if all(replica.device.type == "cuda" for replica in self._replicas):
            try:
                torch.cuda.comm.broadcast(self._weights, out=targets)
                return
            except RuntimeError:
                pass
        with torch.no_grad():
            for target in targets:
                target.copy_(self._weights)

    @torch.no_grad()
    def validation_loss(self, inputs: TokenBatch, targets: TokenBatch) -> float:
        if len(self._replicas) > 1 and not self.distributed:
            ids, target_tensor, is_numpy = self._validate_batch(inputs, targets, target_device=None)
            batch_size = int(ids.shape[0])
            if batch_size > 1:
                active = min(len(self._replicas), batch_size)
                ranges = _partition_batch(batch_size, active)

                def eval_shard(idx: int, start: int, end: int) -> tuple[float, int]:
                    replica = self._replicas[idx]
                    ctx = torch.cuda.device(replica.device) if replica.device.type == "cuda" else nullcontext()
                    with ctx:
                        ids_s = torch.as_tensor(ids[start:end], dtype=torch.long, device=replica.device)
                        tgt_s = torch.as_tensor(target_tensor[start:end], dtype=torch.long, device=replica.device)
                        ce_sum, valid_count, _, _ = self._loss_components_on(
                            replica, ids_s, tgt_s, training=False
                        )
                        return float(ce_sum.item()), int(valid_count.item())

                assert self._pool is not None
                futures = [self._pool.submit(eval_shard, i, s, e) for i, (s, e) in enumerate(ranges)]
                results = [future.result() for future in futures]
                total_ce = sum(r[0] for r in results)
                total_valid = max(sum(r[1] for r in results), 1)
                return total_ce / total_valid

        ids, target_tensor, _ = self._validate_batch(inputs, targets, target_device=self.device)
        assert isinstance(ids, Tensor) and isinstance(target_tensor, Tensor)
        ce_sum, valid_count, _, _ = self._loss_components_on(
            self._replicas[0], ids, target_tensor, training=False
        )
        if self.distributed:
            stats = torch.stack((ce_sum.to(torch.float64), valid_count.to(torch.float64)))
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            return float(stats[0].item() / max(stats[1].item(), 1.0))
        return float(ce_sum / valid_count.clamp_min(1))

    def step(self, inputs: TokenBatch, targets: TokenBatch) -> TrainStepResult:
        if len(self._replicas) > 1:
            return self._multi_device_step(inputs, targets)
        if self.distributed:
            return self._distributed_step(inputs, targets)

        ce, aux, z_loss = self._loss(inputs, targets, training=True)
        moe = self.model.config.moe
        loss = ce if moe is None else ce + moe.aux_loss_coef * aux + moe.router_z_loss_coef * z_loss
        loss.backward()
        with torch.no_grad():
            grads = torch.cat([param.grad.reshape(-1) for param in self._parameters.values()])
            for param in self._parameters.values():
                param.grad = None
            grad_norm = self._update(grads)
            # Transfer step_count alongside scalar metrics in one D2H sync.
            total, ce_value, aux_value, z_value, norm, step_value = torch.stack(
                (loss, ce, aux, z_loss, grad_norm, self._step_count.to(dtype=loss.dtype))
            ).tolist()
        layers = max(1, self.model.config.num_layers)
        return TrainStepResult(total, ce_value, aux_value / layers, z_value / layers, norm, int(step_value))

    def _distributed_step(self, inputs: TokenBatch, targets: TokenBatch) -> TrainStepResult:
        """Execute one data-parallel training step across torch.distributed ranks."""
        ids, target_tensor, _ = self._validate_batch(inputs, targets, target_device=self.device)
        assert isinstance(ids, Tensor) and isinstance(target_tensor, Tensor)
        local_tokens = int(ids.numel())
        local_valid = int((target_tensor >= 0).sum().item())
        counts = torch.tensor([local_valid, local_tokens], dtype=torch.float64, device=self.device)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        global_valid = max(int(counts[0].item()), 1)
        global_tokens = max(int(counts[1].item()), 1)

        ce_sum, _, aux, z_loss = self._loss_components_on(
            self._replicas[0], ids, target_tensor, training=True
        )
        moe = self.model.config.moe
        token_weight = float(local_tokens) / float(global_tokens)
        ce_term = ce_sum / float(global_valid)
        aux_term = aux * token_weight
        z_term = z_loss * token_weight
        loss = ce_term if moe is None else ce_term + moe.aux_loss_coef * aux_term + moe.router_z_loss_coef * z_term
        loss.backward()

        with torch.no_grad():
            grads = torch.cat([param.grad.reshape(-1) for param in self._parameters.values()])
            for param in self._parameters.values():
                param.grad = None
            dist.all_reduce(grads, op=dist.ReduceOp.SUM)
            metrics = torch.stack((loss.detach(), ce_term.detach(), aux_term.detach(), z_term.detach()))
            dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
            grad_norm = self._update(grads)
            total, ce_value, aux_value, z_value, norm, step_value = torch.cat(
                (metrics, torch.stack((grad_norm, self._step_count.to(dtype=metrics.dtype))))
            ).tolist()
        layers = max(1, self.model.config.num_layers)
        return TrainStepResult(total, ce_value, aux_value / layers, z_value / layers, norm, int(step_value))

    def _multi_device_step(self, inputs: TokenBatch, targets: TokenBatch) -> TrainStepResult:
        """Execute one data-parallel training step across all local replicas in one process."""
        ids, target_tensor, is_numpy = self._validate_batch(inputs, targets, target_device=None)
        batch_size = int(ids.shape[0])
        active = min(len(self._replicas), batch_size)
        ranges = _partition_batch(batch_size, active)
        total_tokens = int(ids.shape[0] * ids.shape[1])
        total_valid = max(
            int((target_tensor >= 0).sum()) if is_numpy else int((target_tensor >= 0).sum().item()),
            1,
        )
        moe = self.model.config.moe

        def run_shard(idx: int, start: int, end: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
            replica = self._replicas[idx]
            ctx = torch.cuda.device(replica.device) if replica.device.type == "cuda" else nullcontext()
            with ctx:
                ids_s = torch.as_tensor(ids[start:end], dtype=torch.long, device=replica.device)
                tgt_s = torch.as_tensor(target_tensor[start:end], dtype=torch.long, device=replica.device)
                ce_sum, _, aux, z_loss = self._loss_components_on(replica, ids_s, tgt_s, training=True)
                token_weight = float(ids_s.numel()) / float(total_tokens)
                ce_term = ce_sum / float(total_valid)
                aux_term = aux * token_weight
                z_term = z_loss * token_weight
                loss_s = (
                    ce_term
                    if moe is None
                    else ce_term + moe.aux_loss_coef * aux_term + moe.router_z_loss_coef * z_term
                )
                loss_s.backward()
                grad_s = torch.cat([param.grad.reshape(-1) for param in replica.parameters.values()])
                for param in replica.parameters.values():
                    param.grad = None
                return grad_s, loss_s.detach(), ce_term.detach(), aux_term.detach(), z_term.detach()

        assert self._pool is not None
        futures = [self._pool.submit(run_shard, i, s, e) for i, (s, e) in enumerate(ranges)]
        # Await every shard before aggregating or propagating exceptions.
        outcomes: list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]] = []
        first_error: BaseException | None = None
        for future in futures:
            try:
                outcomes.append(future.result())
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

        active_replicas = [self._replicas[i] for i in range(len(ranges))]
        with torch.no_grad():
            grads = self._reduce_gradients([item[0] for item in outcomes], active_replicas)
            grad_norm = self._update(grads)
            self._broadcast_weights()
            loss_sum = sum(item[1].to(self.device) for item in outcomes)
            ce_sum_val = sum(item[2].to(self.device) for item in outcomes)
            aux_sum_val = sum(item[3].to(self.device) for item in outcomes)
            z_sum_val = sum(item[4].to(self.device) for item in outcomes)
            total, ce_value, aux_value, z_value, norm, step_value = torch.stack(
                (
                    loss_sum,
                    ce_sum_val,
                    aux_sum_val,
                    z_sum_val,
                    grad_norm,
                    self._step_count.to(dtype=loss_sum.dtype),
                )
            ).tolist()
        layers = max(1, self.model.config.num_layers)
        return TrainStepResult(total, ce_value, aux_value / layers, z_value / layers, norm, int(step_value))

    def _update(self, grads: Tensor) -> Tensor:
        # Branchless on-device finite guard avoids mid-step GPU-CPU sync stalls.
        grad_norm = torch.linalg.vector_norm(grads)
        finite = torch.isfinite(grad_norm)
        next_step = self._step_count + finite.to(dtype=self._step_count.dtype)
        safe_step = next_step.clamp_min(1)

        if self.max_grad_norm is not None and self.max_grad_norm > 0.0:
            clip_scale = (self.max_grad_norm * grad_norm.reciprocal()).clamp_max(1.0)
            grads.mul_(clip_scale)
        # Zero out non-finite gradients before moment updates so inf * 0 never leaks NaN.
        safe_grads = torch.where(finite, grads, 0.0)

        # When finite is False, multiply moments by 1.0 and add 0.0 to leave them unchanged.
        self._moment.mul_(torch.where(finite, self.beta1, 1.0)).add_(
            safe_grads, alpha=1.0 - self.beta1
        )
        self._variance.mul_(torch.where(finite, self.beta2, 1.0)).addcmul_(
            safe_grads, safe_grads, value=1.0 - self.beta2
        )
        # Clamp variance and bias-corrected variance so large finite gradients cannot latch to inf.
        fmax = torch.finfo(self._variance.dtype).max
        self._variance.clamp_max_(fmax)

        step_float = safe_step.to(dtype=self._weights.dtype)
        bc1 = 1.0 - self.beta1 ** step_float
        bc2 = 1.0 - self.beta2 ** step_float
        denom = (self._variance / bc2).clamp_max_(fmax).sqrt_().add_(self.eps)

        # Reuse the safe_grads buffer for the parameter update.
        update = safe_grads.copy_(self._moment).div_(bc1).div_(denom)
        del denom
        if self.weight_decay != 0.0:
            update.add_(self._weights, alpha=self.weight_decay)
        update.mul_(torch.where(finite, -self.lr, 0.0))

        if self.compensated_update:
            assert self._residual is not None
            update.add_(self._residual)
            rounded = self._weights + update
            new_residual = torch.where(
                self._weights.abs() >= update.abs(),
                (self._weights - rounded) + update,
                (update - rounded) + self._weights,
            )
            # Zero the residual where rounded overflowed to +/-inf so self._residual
            # cannot be poisoned with NaN/inf.
            new_residual = torch.where(torch.isfinite(rounded), new_residual, 0.0)
            self._residual.copy_(torch.where(finite, new_residual, self._residual))
            self._weights.copy_(torch.where(finite, rounded, self._weights))
        else:
            rounded = self._weights + update
            self._weights.copy_(torch.where(finite, rounded, self._weights))

        self._step_count.copy_(next_step)
        return grad_norm
