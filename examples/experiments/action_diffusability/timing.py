"""Idea A: drop the timing of a demo and keep its path (lossy, fixed function of the recorded actions).

A1  remove frames whose arm command is at rest (|a| < half a human lattice step on every arm axis), except the
    frames around a gripper toggle (GRIP_BEFORE before .. GRIP_AFTER after), which are kept verbatim
A2  A1 + every moving run between those gripper windows re-sampled at constant speed along its path (uniform
    arc length in the 6-D arm-command space), speed = the episode's mean moving speed
A3  as A2 with one speed per task (mean over its demos)

Input / output: [T, D] env actions (dims 0:6 arm delta, 6 gripper, the rest copied from the nearest source frame).
"""
from __future__ import annotations

import numpy as np

REST = np.array([1 / 280] * 3 + [1 / 700] * 3)
GRIP_BEFORE, GRIP_AFTER = 2, 10


def _segments(A):
    arm = A[:, :6]
    moving = (np.abs(arm) >= REST).any(1)
    event = np.zeros(len(A), bool)
    for t in np.flatnonzero(np.diff(A[:, 6]) != 0) + 1:
        event[max(0, t - GRIP_BEFORE): t + GRIP_AFTER] = True
    return moving, event


def mean_speed(A) -> float:
    moving, event = _segments(A)
    m = moving & ~event
    return float(np.linalg.norm(A[m, :6], axis=1).mean()) if m.any() else 0.0


def retime(A: np.ndarray, mode: str, speed: float | None = None) -> np.ndarray:
    A = np.asarray(A, np.float64)
    moving, event = _segments(A)
    if mode == "A1":
        return A[moving | event]
    assert mode in ("A2", "A3"), mode
    v = speed if mode == "A3" else mean_speed(A)
    if not v or v <= 0:  # no moving frame outside the gripper windows
        return A[moving | event]
    out, t = [], 0
    while t < len(A):
        if event[t]:
            out.append(A[t]); t += 1
            continue
        s = t
        while t < len(A) and not event[t]:
            t += 1
        run = A[s:t][moving[s:t]]  # moving, non-event frames of this run, in order
        if len(run) == 0:
            continue
        inc = run[:, :6]
        C = np.concatenate([np.zeros((1, 6)), np.cumsum(inc, 0)])
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(inc, axis=1))])
        L = arc[-1]
        n = max(1, int(round(L / v)))
        q = np.linspace(0, L, n + 1)
        P = np.stack([np.interp(q, arc, C[:, d]) for d in range(6)], 1)
        new = np.repeat(run[-1:], n, 0)  # gripper / other dims: from the source frame at the same arc length
        src = np.clip(np.searchsorted(arc[1:], q[1:], side="left"), 0, len(run) - 1)
        new[:, 6:] = run[src, 6:]
        new[:, :6] = np.diff(P, axis=0)
        out.extend(new)
    return np.clip(np.stack(out), -1, 1) if out else A[:0]
