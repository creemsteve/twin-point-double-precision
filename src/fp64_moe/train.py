from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .config import QUANTIZED_PRECISIONS, Precision
from .model import FP64MoETransformer
from .ops import FloatArray, Weight, log_softmax_forward, softmax_forward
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
    ) -> None:
        self.params = params
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = max_grad_norm
        self.compensated_update = compensated_update
        self.step_count = 0

        def state_for(param: Weight, *, variance: bool = False) -> Weight:
            if isinstance(param, PackedInt4):
                return PackedInt4(param.shape, log_unsigned=variance)
            return np.zeros(param.shape, dtype=np.result_type(param.dtype, np.float32))

        self.m = {name: state_for(param) for name, param in params.items()}
        self.v = {name: state_for(param, variance=True) for name, param in params.items()}
        self.comp = {name: state_for(param) for name, param in params.items()}

    def step(self, grads: dict[str, Weight], *, precision: Precision = "fp64") -> float:
        """Apply one AdamW step and return the pre-clip global gradient L2 norm."""
        sq_norm = 0.0
        for name in self.params:
            g = unpack_weight(grads[name]).astype(self._compute_dtype(name), copy=False)
            sq_norm += float(np.sum(g * g))
        grad_norm = float(np.sqrt(sq_norm))

        clip_coef = 1.0
        if self.max_grad_norm is not None and grad_norm > self.max_grad_norm > 0.0:
            clip_coef = self.max_grad_norm / grad_norm

        self.step_count += 1
        bc1 = 1.0 - (self.beta1 ** self.step_count)
        bc2 = 1.0 - (self.beta2 ** self.step_count)

        for name, param in self.params.items():
            g = unpack_weight(grads[name]).astype(self._compute_dtype(name), copy=False) * clip_coef
            m = self.beta1 * unpack_weight(self.m[name]) + (1.0 - self.beta1) * g
            v = self.beta2 * unpack_weight(self.v[name]) + (1.0 - self.beta2) * (g * g)
            # Retain only packed moments between steps. Bias correction and the
            # elementwise AdamW update use transient compute-dtype arithmetic.
            self._write_state(self.m[name], m)
            self._write_state(self.v[name], v)

            m_hat = m / bc1
            v_hat = v / bc2
            stored = unpack_weight(param)
            weights = stored.astype(m.dtype, copy=False)
            delta = -self.lr * (m_hat / (np.sqrt(v_hat) + self.eps) + self.weight_decay * weights)

            y = delta + unpack_weight(self.comp[name]) if self.compensated_update else delta
            candidate = (weights + y).astype(stored.dtype, copy=False)
            if isinstance(param, PackedInt4):
                param.update(candidate)
                rounded = param.unpack() if self.compensated_update else candidate
            else:
                rounded = quantize(candidate, precision)
            if self.compensated_update:
                # Carry the rounding error from writing back to parameter storage.
                residual = np.where(
                    np.abs(weights) >= np.abs(y),
                    (weights - rounded) + y,
                    (y - rounded) + weights,
                )
                self._write_state(self.comp[name], residual)
            if not isinstance(param, PackedInt4):
                param[...] = rounded

        return grad_norm

    def _compute_dtype(self, name: str) -> np.dtype:
        moment = self.m[name]
        return np.dtype(np.float32) if isinstance(moment, PackedInt4) else moment.dtype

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
    p_teacher = softmax_forward(teacher_logits / t)
    log_p_teacher = log_softmax_forward(teacher_logits / t)
    p_student = softmax_forward(student_logits / t)
    log_p_student = log_softmax_forward(student_logits / t)

    kl_per_token = np.sum(p_teacher * (log_p_teacher - log_p_student), axis=-1)
    loss = float(np.mean(kl_per_token)) * (t * t)
    n_tokens = float(student_logits.shape[0] * student_logits.shape[1])
    d_student = ((p_student - p_teacher) / n_tokens) * t
    return loss, d_student
