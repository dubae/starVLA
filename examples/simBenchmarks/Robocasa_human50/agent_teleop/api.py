"""Robot API that agent-written task policies drive (privileged sim state in, 12-D actions out).

A policy is `policies/<Task>.py` exposing `run(api: RobotAPI) -> None`. It may read any sim
state (fixtures, objects, joints) through `api.env` / `api.sim`, but it moves the robot ONLY
through `api.step()` or the helpers built on it, so every command is recorded as the same
12-D action the human teleoperators produced:

    [0:3]  arm delta position, base frame, in [-1, 1]  (x 0.05 m per step)
    [3:6]  arm delta rotation (axis-angle), base frame, in [-1, 1]  (x 0.5 rad per step)
    [6]    gripper: -1 open, +1 close
    [7:11] base motion = 0 (the human demos never move the base)
    [11]   control mode = -1 (arm mode, as in every human demo)

Teleporting objects/robot or writing sim state is forbidden: the recorded trajectory must be
physically produced by the actions.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

POS_SCALE = 0.05  # m per unit action
ROT_SCALE = 0.5  # rad per unit action


class EpisodeDone(Exception):
    """Raised by step() when the horizon is exhausted."""


class RobotAPI:
    def __init__(self, env, horizon: int, recorder=None, post_success_steps: int = 10):
        self.env, self.sim = env, env.sim
        self.horizon, self.recorder = horizon, recorder
        self.post_success_steps = post_success_steps
        self.t = 0
        self.grip = -1.0
        self.success_t: int | None = None
        self.noise, self.noise_rng = 0.0, np.random.default_rng(0)
        self.obs = env._get_observations(force_update=True)

    # ------------------------------------------------------------------ state
    @property
    def robot(self):
        return self.env.robots[0]

    def eef_pos(self) -> np.ndarray:
        """End-effector position, world frame."""
        return np.array(self.obs["robot0_eef_pos"], dtype=float)

    def eef_quat(self) -> np.ndarray:
        """End-effector orientation, world frame, xyzw."""
        return np.array(self.obs["robot0_eef_quat"], dtype=float)

    def base_rot(self) -> R:
        return R.from_quat(self.obs["robot0_base_quat"])  # xyzw, world <- base

    def base_pos(self) -> np.ndarray:
        return np.array(self.obs["robot0_base_pos"], dtype=float)

    def gripper_qpos(self) -> np.ndarray:
        return np.array(self.obs["robot0_gripper_qpos"], dtype=float)

    def body_pos(self, name: str) -> np.ndarray:
        return np.array(self.sim.data.body_xpos[self.sim.model.body_name2id(name)])

    def site_pos(self, name: str) -> np.ndarray:
        return np.array(self.sim.data.site_xpos[self.sim.model.site_name2id(name)])

    def geom_pos(self, name: str) -> np.ndarray:
        return np.array(self.sim.data.geom_xpos[self.sim.model.geom_name2id(name)])

    def success(self) -> bool:
        return bool(self.env._check_success())

    @property
    def done(self) -> bool:
        return self.success_t is not None

    # ------------------------------------------------------------------ act
    def step(self, arm_pos=(0, 0, 0), arm_rot=(0, 0, 0), grip: float | None = None) -> dict:
        """One env step with normalized base-frame deltas (each clipped to [-1, 1])."""
        if self.t >= self.horizon:
            raise EpisodeDone(f"horizon {self.horizon} reached")
        if grip is not None:
            self.grip = 1.0 if grip > 0 else -1.0
        a = np.zeros(12)
        a[0:3] = np.asarray(arm_pos, dtype=float)
        a[3:6] = np.asarray(arm_rot, dtype=float)
        if self.noise > 0:  # retry-only exploration noise on the arm command (collect.py --retry-noise)
            a[0:6] += self.noise_rng.normal(0.0, self.noise, 6)
        a[0:6] = np.clip(a[0:6], -1, 1)
        a[6] = self.grip
        a[11] = -1.0
        if self.recorder is not None:
            self.recorder.add(self.obs, a, self.sim.get_state().flatten())
        self.obs, _, _, _ = self.env.step(a)
        self.t += 1
        if self.success_t is None and self.success():
            self.success_t = self.t
        return self.obs

    def world_to_base(self, v_world) -> np.ndarray:
        return self.base_rot().inv().apply(np.asarray(v_world, dtype=float))

    def move_to(self, pos=None, quat=None, grip: float | None = None, pos_tol=0.01, rot_tol=0.05,
                max_steps=150, gain=1.0, max_speed=1.0, stop_on_success=False) -> bool:
        """Closed-loop servo of the eef to a world-frame pose (pos [m], quat xyzw). Returns reached."""
        for _ in range(max_steps):
            if stop_on_success and self.done:
                return True
            dp_w = np.zeros(3) if pos is None else np.asarray(pos, float) - self.eef_pos()
            if quat is None:
                rv_w = np.zeros(3)
            else:
                rv_w = (R.from_quat(quat) * R.from_quat(self.eef_quat()).inv()).as_rotvec()
            if np.linalg.norm(dp_w) < pos_tol and np.linalg.norm(rv_w) < rot_tol:
                return True
            a_pos = np.clip(gain * self.world_to_base(dp_w) / POS_SCALE, -max_speed, max_speed)
            a_rot = np.clip(gain * self.world_to_base(rv_w) / ROT_SCALE, -max_speed, max_speed)
            self.step(a_pos, a_rot, grip)
        return False

    def move_by(self, delta_world, **kw) -> bool:
        return self.move_to(pos=self.eef_pos() + np.asarray(delta_world, float), **kw)

    def gripper(self, close: bool, steps: int = 12):
        for _ in range(steps):
            self.step(grip=1.0 if close else -1.0)

    def hold(self, steps: int):
        for _ in range(steps):
            self.step()

    def finish(self):
        """After success, idle `post_success_steps` steps (human demos also end shortly after success)."""
        n = 0
        while self.done and n < self.post_success_steps and self.t < self.horizon:
            self.step()
            n += 1
