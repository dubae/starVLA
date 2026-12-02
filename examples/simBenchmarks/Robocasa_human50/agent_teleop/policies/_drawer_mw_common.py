"""Shared helpers for the drawer / microwave policies (OpenDrawer, CloseDrawer, TurnOn/OffMicrowave)."""
import numpy as np
from scipy.spatial.transform import Rotation as R


def fixture_outward(fxtr) -> np.ndarray:
    """Unit world vector pointing out of the fixture front (towards the robot)."""
    th = float(fxtr.rot)
    return np.array([np.sin(th), -np.cos(th), 0.0])


def facing_quat(api, approach_dir, close_axis) -> np.ndarray:
    """xyzw quat whose gripper z (approach) = approach_dir and finger axis (y) = +-close_axis,
    choosing the sign closest to the current eef orientation."""
    z = np.asarray(approach_dir, float); z /= np.linalg.norm(z)
    best, cur = None, R.from_quat(api.eef_quat())
    for s in (1.0, -1.0):
        y = s * np.asarray(close_axis, float); y = y - y.dot(z) * z; y /= np.linalg.norm(y)
        x = np.cross(y, z)
        q = R.from_matrix(np.stack([x, y, z], axis=1))
        ang = (q * cur.inv()).magnitude()
        if best is None or ang < best[0]:
            best = (ang, q.as_quat())
    return best[1]


def servo(api, pos, quat=None, steps=150, tol=0.01, speed=1.0, grip=None, rot_tol=0.05):
    return api.move_to(pos=pos, quat=quat, grip=grip, pos_tol=tol, rot_tol=rot_tol, max_steps=steps,
                       max_speed=speed, stop_on_success=True)


def press(api, button: str, want_on: bool):
    """Microwave: closed gripper pointing horizontally into the front, poke `button` until the
    on/off state flips, then retreat so the gripper is far from the button."""
    env = api.env
    mw = env.microwave
    n = fixture_outward(mw)
    up = np.array([0.0, 0.0, 1.0])
    gname = f"{mw.naming_prefix}{button}"
    b = api.geom_pos(gname)
    q = facing_quat(api, -n, up)
    dz = api.rng.uniform(-0.005, 0.005)
    api.gripper(True, 6)
    servo(api, b + n * 0.12 + up * dz, q, steps=150, tol=0.015, grip=1)
    servo(api, b + n * 0.06 + up * dz, q, steps=60, tol=0.008, grip=1)
    # poke: advance in small increments until the state flips
    for k in range(40):
        if mw.get_state()["turned_on"] == want_on:
            break
        tgt = api.geom_pos(gname) + up * dz - n * (0.005 * k - 0.01)
        servo(api, tgt, q, steps=3, tol=0.004, speed=0.3, grip=1)
    # retreat until the gripper is far from the button
    b = api.geom_pos(gname)
    servo(api, b + n * 0.22, q, steps=80, tol=0.02, speed=0.8, grip=1)
    for _ in range(20):
        if api.done:
            break
        api.step(grip=1)

