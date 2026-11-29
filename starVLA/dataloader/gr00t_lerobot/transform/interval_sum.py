"""Interval-sum action target (exp/interval-sum).

The model predicts, for each chunk slot i, the normalized interval sum of the raw command
    S_i = sum_{k<=i} a_{t+k},   y_i = (S_i - mean_i) / std_i * scale_d
instead of the raw a_i. ``unapply`` inverts it exactly: a_i = S_i - S_{i-1} (S_{-1} = 0), so the
policy server returns ordinary per-step commands and the eval client needs no change.

Apply it to raw (un-normalized) action keys, before any min-max normalization of other keys.
"""

from typing import Any

import numpy as np
import torch
from pydantic import Field, PrivateAttr

from .base import InvertibleModalityTransform


class ActionIntervalSumTransform(InvertibleModalityTransform):
    """Cumulative sum along the chunk axis + per-slot standardization, for the keys in ``apply_to``.

    ``key_slices`` maps each key to its [start, end) columns in the ``mean`` / ``std`` / ``scale``
    statistics (shape (H, D) / (H, D) / (D,)).
    """

    key_slices: dict[str, list[int]] = Field(..., description="key -> [start, end) in the stats columns")
    mean: list[list[float]] = Field(..., description="(H, D) per-slot mean of S_i")
    std: list[list[float]] = Field(..., description="(H, D) per-slot std of S_i")
    scale: list[float] = Field(..., description="(D,) output std per dimension")
    _mean: np.ndarray = PrivateAttr()
    _std: np.ndarray = PrivateAttr()
    _scale: np.ndarray = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        self._mean = np.asarray(self.mean, dtype=np.float64)
        self._std = np.maximum(np.asarray(self.std, dtype=np.float64), 1e-8)
        self._scale = np.asarray(self.scale, dtype=np.float64)
        for k in self.apply_to:
            assert k in self.key_slices, f"{k} has no stats columns"

    def model_dump(self, *args, **kwargs):
        # keep the large stats out of serialized configs
        if kwargs.get("mode", "python") == "json":
            return {"apply_to": self.apply_to, "key_slices": self.key_slices}
        return super().model_dump(*args, **kwargs)

    def _stats(self, key: str, T: int, like: torch.Tensor):
        s, e = self.key_slices[key]
        assert T <= len(self._mean), f"chunk length {T} > stats horizon {len(self._mean)}"
        cast = lambda x: torch.as_tensor(x, dtype=like.dtype, device=like.device)
        return cast(self._mean[:T, s:e]), cast(self._std[:T, s:e]), cast(self._scale[s:e])

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data:
                continue
            x = data[key]
            assert isinstance(x, torch.Tensor), f"{key}: expected torch.Tensor, got {type(x)}"
            T = x.shape[-2]
            mean, std, scale = self._stats(key, T, x)
            data[key] = (torch.cumsum(x, dim=-2) - mean) / std * scale
        return data

    def unapply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data:
                continue
            y = data[key]
            was_numpy = isinstance(y, np.ndarray)
            y = torch.as_tensor(y)
            if not torch.is_floating_point(y):
                y = y.double()
            T = y.shape[-2]
            mean, std, scale = self._stats(key, T, y)
            S = y / scale * std + mean
            a = torch.diff(S, dim=-2, prepend=torch.zeros_like(S[..., :1, :]))
            data[key] = a.numpy() if was_numpy else a
        return data
