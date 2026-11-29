"""Execution-side options for a predicted action chunk (exp/interval-sum, eval only).

Default (``lpf_hz=None, track_gain=0``) sends the predicted 12-D commands unchanged (open loop).

- ``lpf_hz``: zero-phase Butterworth low-pass (order 2, 20 Hz control) along the chunk on the arm
  command (dims 0:6), applied to the whole predicted chunk before truncation to ``n_action_steps``.
- ``track_gain`` K > 0: closed-loop tracking inside the chunk. At the query the eef pose (robot-base
  frame) p_t, q_t is stored; for step k the command is
      u_k = clip(ff_k + K * e_pos / G_POS, K * e_rot / G_ROT added to the rotation dims)
  with ff_k the predicted command, e_pos = D_k - (p - p_t), e_rot = rotvec(Q_k (q q_t^-1)^-1).
  The reference (D_k, Q_k) = pose before step k relative to the chunk start is
    * ``track_ref="learned"``: predicted by the model (dims 12:15 / 15:19, relpose checkpoints);
    * ``track_ref="nominal"``: the motion the predicted commands produce through the command->motion
      impulse response identified on the Human-50 training data (``H_POS`` / ``H_ROT``), including
      the commands executed before the query.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as R

# command -> per-step eef motion impulse response (base frame), least squares on 300 training episodes
# (exp/interval-sum, research/robocasa_h50_action_audit/relpose/lag_model.py); R2 0.84 (pos) / 0.81 (rot)
H_POS = np.array([0.0058, 0.00363, 0.00083, 0.00039, 0.00025, 0.00026, 0.00031, -0.00061])  # m per unit
H_ROT = np.array([0.04534, 0.0339, 0.00857, 0.00362, 0.00181, 0.00127, 0.00155, -0.00073])  # rad per unit
G_POS, G_ROT = float(H_POS.sum()), float(H_ROT.sum())  # steady-state gains 0.0109 m, 0.0953 rad


def lowpass_arm(chunk: np.ndarray, hz: Optional[float]) -> np.ndarray:
    if not hz:
        return chunk
    b, a = butter(2, hz / 10.0)
    out = np.array(chunk, dtype=np.float64, copy=True)
    out[:, :6] = filtfilt(b, a, out[:, :6], axis=0, padtype="odd", padlen=min(15, len(out) - 1))
    return out


def _pose(obs):
    return np.asarray(obs["robot0_base_to_eef_pos"], np.float64), R.from_quat(np.asarray(obs["robot0_base_to_eef_quat"], np.float64))


class ChunkExecutor:
    def __init__(self, track_gain: float = 0.0, track_ref: str = "nominal"):
        assert track_ref in ("nominal", "learned"), track_ref
        self.K, self.ref = float(track_gain), track_ref
        self.history = np.zeros((len(H_POS) - 1, 6))  # last executed arm commands (for the nominal reference)
        self.err_pos, self.err_rot, self.n_clip, self.n = [], [], 0, 0

    def reset(self):
        self.history[:] = 0

    def start(self, chunk: np.ndarray, obs) -> None:
        """chunk: (n, D>=12) predicted actions of this query (already low-passed / truncated)."""
        self.chunk, self.k = np.asarray(chunk, np.float64), 0
        self.p0, self.r0 = _pose(obs)
        n = len(self.chunk)
        if self.K <= 0:
            return
        if self.ref == "learned":
            assert self.chunk.shape[1] >= 19, "track_ref=learned needs a relpose checkpoint (19-D actions)"
            self.D = self.chunk[:, 12:15]
            self.Q = R.from_quat(self.chunk[:, 15:19])
        else:
            u = np.concatenate([self.history, self.chunk[:, :6]])          # (h + n, 6)
            m = len(self.history)
            vp = np.stack([np.convolve(u[:, d], H_POS)[: len(u)] for d in range(3)], 1)[m:]
            vr = np.stack([np.convolve(u[:, 3 + d], H_ROT)[: len(u)] for d in range(3)], 1)[m:]
            self.D = np.concatenate([np.zeros((1, 3)), np.cumsum(vp, 0)])[:n]
            rots = [R.identity()]
            for w in vr[:-1]:
                rots.append(R.from_rotvec(w) * rots[-1])
            self.Q = R.concatenate(rots)

    def command(self, obs) -> np.ndarray:
        k, self.k = self.k, self.k + 1
        u = self.chunk[k, :12].copy()
        if self.K > 0 and k > 0:
            p, r = _pose(obs)
            e_pos = self.D[k] - (p - self.p0)
            e_rot = (self.Q[k] * (r * self.r0.inv()).inv()).as_rotvec()
            u[:3] += self.K * e_pos / G_POS
            u[3:6] += self.K * e_rot / G_ROT
            self.err_pos.append(float(np.linalg.norm(e_pos))); self.err_rot.append(float(np.linalg.norm(e_rot)))
            self.n_clip += int(np.any(np.abs(u[:6]) > 1))
            u[:6] = np.clip(u[:6], -1, 1)
        self.n += 1
        self.history = np.concatenate([self.history[1:], u[None, :6]])
        return u

    def stats(self) -> dict:
        if not self.err_pos:
            return {}
        return {"track_err_mm": round(1000 * float(np.mean(self.err_pos)), 2),
                "track_err_deg": round(float(np.rad2deg(np.mean(self.err_rot))), 2),
                "track_clip_frac": round(self.n_clip / max(self.n, 1), 4)}
