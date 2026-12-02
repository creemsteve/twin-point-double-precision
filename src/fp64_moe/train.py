from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from .config import PRECISIONS, QUANTIZED_PRECISIONS, Precision
from .model import FP64MoETransformer
from .ops import FloatArray, Weight, log_softmax_forward
from .quantization import PackedInt4, quantize, unpack_weight


class FP64AdamW:
    """AdamW with compensated updates and packed state for INT4 weights."""

    def __init__(
        self,
        params: dict[str, Weight],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-12,
        weight_decay: float = 0.01,
        max_grad_norm: float | None = 1.0,
        compensated_update: bool = True,
        precision: Precision = "fp64",
    ) -> None:
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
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

        self.params = params
        self.lr = lr_f
        self.beta1, self.beta2 = beta1_f, beta2_f
        self.eps = eps_f
        self.weight_decay = wd_f
        self.max_grad_norm = max_grad_norm
        self.compensated_update = compensated_update
        self.precision: Precision = precision
        self.step_count = 0

        def state_for(param: Weight, *, variance: bool = False) -> Weight:
            if isinstance(param, PackedInt4):
                return PackedInt4(param.shape, log_unsigned=variance)
            return np.zeros(param.shape, dtype=np.result_type(param.dtype, np.float32))

        self.m = {name: state_for(param) for name, param in params.items()}
        self.v = {name: state_for(param, variance=True) for name, param in params.items()}
        # Only allocate compensation buffers when compensated updates are enabled.
        self.comp: dict[str, Weight] = (
            {name: state_for(param) for name, param in params.items()}
            if compensated_update
            else {}
        )

    def step(self, grads: dict[str, Weight], *, precision: Precision | None = None) -> float:
        """Apply one AdamW step and return the pre-clip global gradient L2 norm."""
        active_precision = self.precision if precision is None else precision
        if active_precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {active_precision!r}")

        # Stream gradient L2 norm without retaining unpacked INT4 tensors simultaneously.
        sq_norm = 0.0
        for name in self.params:
            grad = grads[name]
            g = grad.unpack() if isinstance(grad, PackedInt4) else grad
            if g.dtype == np.float64:
                sq_norm += float(np.dot(g.ravel(), g.ravel()))
            else:
                # Accumulate squared norm in FP64 to avoid premature FP32 overflow on large gradients.
                g64 = g.astype(np.float64, copy=False)
                sq_norm += float(np.dot(g64.ravel(), g64.ravel()))
        grad_norm = float(np.sqrt(sq_norm))
        # Guard against non-finite gradients before clipping/moment updates to avoid inf*0=NaN.
        if not np.isfinite(grad_norm):
            return grad_norm

        clip_coef = 1.0
        if self.max_grad_norm is not None and grad_norm > self.max_grad_norm > 0.0:
            clip_coef = self.max_grad_norm / grad_norm

        next_step = self.step_count + 1
        bc1 = 1.0 - (self.beta1 ** next_step)
        bc2 = 1.0 - (self.beta2 ** next_step)

        has_packed = any(isinstance(p, PackedInt4) for p in self.params.values())
        staged: list[tuple[str, Weight, Weight, Weight, Weight | None]] = []
        if not has_packed:
            self.step_count = next_step

        for name, param in self.params.items():
            compute_dtype = self._compute_dtype(name)
            g = unpack_weight(grads[name]).astype(compute_dtype, copy=False)
            if clip_coef != 1.0:
                g = g * compute_dtype.type(clip_coef)

            m_state = self.m[name]
            if isinstance(m_state, PackedInt4):
                m = (
                    compute_dtype.type(self.beta1) * m_state.unpack()
                    + compute_dtype.type(1.0 - self.beta1) * g
                )
                m_target: Weight = PackedInt4(m_state.shape, log_unsigned=m_state.log_unsigned)
                m_target.update(m)
            elif has_packed:
                m = (
                    compute_dtype.type(self.beta1) * m_state
                    + compute_dtype.type(1.0 - self.beta1) * g
                )
                m_target = m
            else:
                # Update dense moments in-place to avoid per-step buffer churn.
                m_state *= compute_dtype.type(self.beta1)
                m_state += compute_dtype.type(1.0 - self.beta1) * g
                m = m_state
                m_target = m_state

            v_state = self.v[name]
            with np.errstate(over="ignore"):
                if isinstance(v_state, PackedInt4):
                    v = (
                        compute_dtype.type(self.beta2) * v_state.unpack()
                        + compute_dtype.type(1.0 - self.beta2) * (g * g)
                    )
                    if not np.isfinite(v).all():
                        # Guard against squaring overflow before PackedInt4.update() raises.
                        v = np.where(np.isfinite(v), v, np.finfo(v.dtype).max)
                    v_target: Weight = PackedInt4(v_state.shape, log_unsigned=v_state.log_unsigned)
                    v_target.update(v)
                elif has_packed:
                    v = (
                        compute_dtype.type(self.beta2) * v_state
                        + compute_dtype.type(1.0 - self.beta2) * (g * g)
                    )
                    if not np.isfinite(v).all():
                        np.copyto(v, np.finfo(v.dtype).max, where=~np.isfinite(v))
                    v_target = v
                else:
                    v_state *= compute_dtype.type(self.beta2)
                    g_sq = g * g
                    g_sq *= compute_dtype.type(1.0 - self.beta2)
                    v_state += g_sq
                    del g_sq
                    if not np.isfinite(v_state).all():
                        np.copyto(v_state, np.finfo(v_state.dtype).max, where=~np.isfinite(v_state))
                    v = v_state
                    v_target = v_state

                m_hat = m / compute_dtype.type(bc1)
                v_hat = v / compute_dtype.type(bc2)
                if not np.isfinite(v_hat).all():
                    # Clamp bias-corrected variance so v / bc2 cannot re-overflow to inf.
                    np.copyto(v_hat, np.finfo(v_hat.dtype).max, where=~np.isfinite(v_hat))

            stored = unpack_weight(param)
            weights = stored.astype(compute_dtype, copy=False)
            denom = np.sqrt(v_hat)
            denom += compute_dtype.type(self.eps)
            step_dir = m_hat
            step_dir /= denom
            del denom
            if self.weight_decay != 0.0:
                step_dir += compute_dtype.type(self.weight_decay) * weights
            step_dir *= compute_dtype.type(-self.lr)
            delta = step_dir

            if self.compensated_update:
                delta += unpack_weight(self.comp[name])
            y = delta
            # Overflow is handled below (PackedInt4.update raises ValueError or the
            # non-packed residual guard zeroes non-finite entries); suppress NumPy's warning.
            with np.errstate(over="ignore"):
                candidate = (weights + y).astype(stored.dtype, copy=False)

            if isinstance(param, PackedInt4):
                p_target: Weight = PackedInt4(param.shape, log_unsigned=param.log_unsigned)
                p_target.update(candidate)
                r_target: Weight | None = None
                if self.compensated_update:
                    rounded = p_target.unpack()
                    residual = np.where(
                        np.abs(weights) >= np.abs(y),
                        (weights - rounded) + y,
                        (y - rounded) + weights,
                    )
                    comp_state = self.comp[name]
                    if isinstance(comp_state, PackedInt4):
                        r_target = PackedInt4(comp_state.shape, log_unsigned=comp_state.log_unsigned)
                        r_target.update(residual)
                    else:
                        r_target = residual
                staged.append((name, m_target, v_target, p_target, r_target))
            else:
                rounded = quantize(candidate, active_precision)
                r_target = None
                if self.compensated_update:
                    # Carry the rounding error from writing back to parameter storage.
                    # Guard against NaN/inf when rounded overflows to +/-inf so self.comp[name]
                    # is never poisoned.
                    with np.errstate(invalid="ignore", over="ignore"):
                        raw_residual = np.where(
                            np.abs(weights) >= np.abs(y),
                            (weights - rounded) + y,
                            (y - rounded) + weights,
                        )
                    residual = np.where(np.isfinite(rounded), raw_residual, compute_dtype.type(0.0))
                    if has_packed:
                        r_target = residual
                    else:
                        self._write_state(self.comp[name], residual)
                if has_packed:
                    staged.append((name, m_target, v_target, rounded, r_target))
                else:
                    param[...] = rounded

        if has_packed:
            # Commit all staged INT4/mixed updates atomically after finiteness checks pass.
            self.step_count = next_step
            for name, m_new, v_new, p_new, r_new in staged:
                self._commit_state(self.m[name], m_new)
                self._commit_state(self.v[name], v_new)
                self._commit_state(self.params[name], p_new)
                if r_new is not None:
                    self._commit_state(self.comp[name], r_new)

        return grad_norm

    def _compute_dtype(self, name: str) -> np.dtype:
        moment = self.m[name]
        return np.dtype(np.float32) if isinstance(moment, PackedInt4) else moment.dtype

    @staticmethod
    def _commit_state(target: Weight, value: Weight) -> None:
        if isinstance(target, PackedInt4):
            assert isinstance(value, PackedInt4)
            target.codes[...] = value.codes
            target.peaks[...] = value.peaks
        else:
            assert not isinstance(value, PackedInt4)
            target[...] = value

    @staticmethod
    def _write_state(state: Weight, values: FloatArray) -> None:
        if isinstance(state, PackedInt4):
            state.update(values)
        else:
            state[...] = values


@dataclass
class TrainStepResult:
    total_loss: float
    ce_loss: float
    aux_loss: float
    z_loss: float
    grad_norm: float
    step: int


def train_step(
    model: FP64MoETransformer,
    optimizer: FP64AdamW,
    input_ids: NDArray[np.int64] | list[list[int]],
    targets: NDArray[np.int64] | list[list[int]],
) -> TrainStepResult:
    """Execute one forward + analytical backward + AdamW step."""
    metrics, grads = model.forward_with_loss(input_ids, targets, include_aux_loss=True)
    if model.config.precision in QUANTIZED_PRECISIONS:
        # Apply the rounding residual inside the optimizer's compensated update.
        grad_norm = optimizer.step(grads, precision=model.config.precision)
    else:
        grad_norm = optimizer.step(grads)
    return TrainStepResult(
        total_loss=metrics["total_loss"],
        ce_loss=metrics["ce_loss"],
        aux_loss=metrics["aux_loss"],
        z_loss=metrics["z_loss"],
        grad_norm=grad_norm,
        step=optimizer.step_count,
    )


def compute_kl_distillation_loss(
    student_logits: FloatArray,
    teacher_logits: FloatArray,
    temperature: float = 1.0,
) -> tuple[float, FloatArray]:
    """Compute KL(P_teacher || P_student) and gradient w.r.t. student_logits."""
    t = float(temperature)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be positive and finite, got {temperature}")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"student_logits shape {student_logits.shape} != teacher_logits shape {teacher_logits.shape}"
        )
    if student_logits.ndim < 1 or student_logits.shape[-1] <= 0:
        raise ValueError(f"Logits must have non-empty vocab dimension, got {student_logits.shape}")
    # Support both 2D [N, V] and 3D [B, T, V] logit layouts.
    n_tokens = int(np.prod(student_logits.shape[:-1]))
    if n_tokens <= 0:
        raise ValueError(f"Logits must contain at least one token, got {student_logits.shape}")

    # Cast scalars to the compute dtype so FP32 logits are not implicitly upcast to
    # FP64 on NumPy 1.26.
    teacher_dtype = np.result_type(teacher_logits.dtype, np.float32)
    student_dtype = np.result_type(student_logits.dtype, np.float32)
    log_p_teacher = log_softmax_forward(teacher_logits / teacher_dtype.type(t))
    log_p_student = log_softmax_forward(student_logits / student_dtype.type(t))
    p_teacher = np.exp(log_p_teacher)
    p_student = np.exp(log_p_student)

    # Zero-probability teacher entries (e.g. -inf masked logits) have 0 * log(0/q) = 0;
    # guard with np.where so 0 * (-inf - (-inf)) cannot produce NaN.
    with np.errstate(invalid="ignore"):
        kl_terms = np.where(
            p_teacher > 0.0,
            p_teacher * (log_p_teacher - log_p_student),
            p_teacher.dtype.type(0.0),
        )
    kl_per_token = np.sum(kl_terms, axis=-1)
    loss = float(np.mean(kl_per_token)) * (t * t)
    grad_dtype = np.result_type(p_student.dtype, p_teacher.dtype)
    d_student = ((p_student - p_teacher) / grad_dtype.type(n_tokens)) * grad_dtype.type(t)
    return loss, d_student
