"""Relative eef pose trajectory target (exp/interval-sum, variant 3 "relpose").

Two extra action keys read the *recorded* end-effector pose (robot-base frame) at every chunk step,
``p_{t+i}`` (3-D) and ``q_{t+i}`` (xyzw quaternion). This transform turns them into the pose reached
before command ``a_{t+i}`` relative to the chunk start,
    D_i = p_{t+i} - p_t,      Q_i = q_{t+i} * q_t^{-1}   (base-frame rotation, w >= 0),
and standardizes each slot: y_i = (x_i - mean_i) / std_i * scale_d. Unlike the interval sum of the
commands, this is what the robot actually did (it includes the controller lag / saturation), so it can
serve as the reference trajectory of a closed-loop tracking controller in the eval client.

``unapply`` returns D_i and the unit quaternion Q_i (the absolute pose is not recoverable without p_t,
the eval client adds its own current pose).
"""

from typing import Any

import numpy as np
import torch
from pydantic import Field, PrivateAttr

from .base import InvertibleModalityTransform


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of xyzw quaternions (broadcasting)."""
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], -1)


def quat_inv(q: np.ndarray) -> np.ndarray:
    return q * np.array([-1.0, -1.0, -1.0, 1.0]) / np.sum(q * q, -1, keepdims=True)


def relative_pose(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(..., T, 3) positions and (..., T, 4) xyzw quats -> pose relative to slot 0 (base frame)."""
    D = p - p[..., :1, :]
    Q = quat_mul(q, quat_inv(q[..., :1, :]))
    Q = Q / np.linalg.norm(Q, axis=-1, keepdims=True)
    return D, np.where(Q[..., 3:4] < 0, -Q, Q)


class ActionRelPoseTransform(InvertibleModalityTransform):
    """``apply_to`` = [position key (3-D), quaternion key (4-D)], in that order. Stats are (H, 7) / (7,)
    over the concatenated [D (3), Q (4)] columns."""

    mean: list[list[float]] = Field(..., description="(H, 7) per-slot mean of [D, Q]")
    std: list[list[float]] = Field(..., description="(H, 7) per-slot std of [D, Q] (slot 0 is constant -> 1)")
    scale: list[float] = Field(..., description="(7,) output std per column")
    _mean: np.ndarray = PrivateAttr()
    _std: np.ndarray = PrivateAttr()
    _scale: np.ndarray = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        assert len(self.apply_to) == 2, "apply_to must be [position key, quaternion key]"
        self._mean = np.asarray(self.mean, dtype=np.float64)
        std = np.asarray(self.std, dtype=np.float64)
        self._std = np.where(std < 1e-6, 1.0, std)
        self._scale = np.asarray(self.scale, dtype=np.float64)

    def model_dump(self, *args, **kwargs):
        if kwargs.get("mode", "python") == "json":
            return {"apply_to": self.apply_to}
        return super().model_dump(*args, **kwargs)

    def _norm(self, T: int):
        assert T <= len(self._mean), f"chunk length {T} > stats horizon {len(self._mean)}"
        return self._mean[:T], self._std[:T], self._scale

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        kp, kq = self.apply_to
        if kp not in data:
            return data
        p, q = data[kp], data[kq]
        like = p
        D, Q = relative_pose(np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64))
        x = np.concatenate([D, Q], -1)
        mean, std, scale = self._norm(x.shape[-2])
        y = (x - mean) / std * scale
        cast = (lambda v: torch.as_tensor(v, dtype=like.dtype)) if isinstance(like, torch.Tensor) else (lambda v: v)
        data[kp], data[kq] = cast(y[..., :3]), cast(y[..., 3:])
        return data

    def unapply(self, data: dict[str, Any]) -> dict[str, Any]:
        kp, kq = self.apply_to
        if kp not in data:
            return data
        was_tensor = isinstance(data[kp], torch.Tensor)
        y = np.concatenate([np.asarray(data[kp], dtype=np.float64), np.asarray(data[kq], dtype=np.float64)], -1)
        mean, std, scale = self._norm(y.shape[-2])
        x = y / scale * std + mean
        D, Q = x[..., :3], x[..., 3:]
        Q = Q / np.maximum(np.linalg.norm(Q, axis=-1, keepdims=True), 1e-8)
        cast = torch.as_tensor if was_tensor else (lambda v: v)
        data[kp], data[kq] = cast(D), cast(Q)
        return data
