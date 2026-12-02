"""OpenDrawer: grasp the horizontal handle bar with a near-horizontal gripper (fingers closing
across the bar), pull straight out along the slide axis; on a miss or slip, return to the start
pose and re-grasp with the next approach variant.
Drawer beside a fridge whose front sticks out between the robot and the handle: a straight reach
drives the forearm into the fridge corner (and the arm shoves the base back), so the hand first
travels out to the side and down in its start orientation (the upper arm swings out sideways),
then turns horizontal and goes in to the handle from the side of the fridge (SIDE variant)."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("_drawer_mw_common", Path(__file__).with_name("_drawer_mw_common.py"))
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)


# Approach variants: yaw towards the drawer side and pitch down, in degrees. A gripper pointing straight into the drawer
# cannot get down to handle height when the drawer is off to the side (shoulder joint limit), a
# steeper pitch makes the hand hit the counter-top overhang, and the arm's redundancy makes the
# reachable set path dependent, so a few nearby approach angles are tried in turn.
# (yaw, pitch, grasp-point shift along the bar towards the robot [m]); the shifted variants reach
# the handles that are furthest to the side.
ANGLES = [(20, 10, 0.0), (30, 10, 0.02), (15, 5, 0.02), (25, 10, 0.02), (20, 0, 0.02), (25, 5, 0.0)]
SIDE = (0, 0, 0.0)  # straight in, gripper horizontal; reached via side waypoints (see _side_path)


def _blocked_by_fridge(api, h):
    """Lateral distance (base frame) of the near side of a fridge standing between the robot and the
    handle (its front well in front of the handle, its side between robot and handle), else None."""
    sim, m = api.sim, api.sim.model
    B = lambda p: api.world_to_base(np.asarray(p) - api.base_pos())
    hb = B(h)
    sgn = np.sign(hb[1])
    Rb = api.base_rot().inv().as_matrix()
    for g in range(m.ngeom):
        name = m.geom_id2name(g) or ""
        if not name.startswith("fridge") or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        c = B(sim.data.geom_xpos[g])
        half = np.abs(Rb @ sim.data.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g] if m.geom_type[g] == 6 \
            else np.full(3, m.geom_rbound[g])
        lo, hi = c - half, c + half
        side = hi[1] if sgn > 0 else -lo[1]  # fridge edge towards the handle side
        if lo[0] < hb[0] - 0.05 and lo[2] < hb[2] + 0.2 and hi[2] > hb[2] and 0.0 < side < abs(hb[1]) - 0.1:
            return side
    return None


def _side_path(api, h, q, side):
    """Out to the handle's side and down with the start orientation, then turn to q (see docstring)."""
    hb = api.world_to_base(h - api.base_pos())
    sgn, y = np.sign(hb[1]), side + 0.25  # hand well clear of the fridge side
    j = api.rng.uniform(-0.02, 0.02, 3)
    W = lambda x, yy, z: api.base_pos() + api.base_rot().apply([x + j[0], sgn * (yy + j[1]), z + j[2]])
    C.servo(api, W(0.10, y + 0.05, hb[2] + 0.42), None, steps=60, tol=0.03, grip=-1)
    C.servo(api, W(0.15, y + 0.10, hb[2] + 0.17), q, steps=60, tol=0.03, grip=-1, rot_tol=0.2)


def _frame(api, dr, n, up, psi, phi):
    lat = np.cross(up, n)
    if (api.geom_pos(dr.handle_name) - api.base_pos()) @ lat < 0:
        lat = -lat  # lateral direction from the robot towards the handle
    psi, phi = np.radians(psi), np.radians(phi)
    hor = -n * np.cos(psi) + lat * np.sin(psi)
    a = hor * np.cos(phi) - up * np.sin(phi)         # approach direction (into the drawer)
    cl = up * np.cos(phi) + hor * np.sin(phi)        # finger closing axis (perpendicular to the bar)
    return a, C.facing_quat(api, a, cl), lat


def _door_open_m(env, dr):
    return -float(env.sim.data.qpos[env.sim.model.joint_name2id(f"{dr.name}_slidejoint")])


def _holding(api, settle=False, width=False):
    if settle:  # after closing: wait until the fingers have stopped
        for _ in range(4 if width else 1):
            g0 = api.gripper_qpos()
            api.gripper(True, 3)
            if np.abs(api.gripper_qpos() - g0).max() <= 0.002:
                break
        else:
            return False
    g = api.gripper_qpos()
    if width:  # hand at its reach limit grips off-centre: one finger may close further than the other
        return 0.012 < (g[0] - g[1]) < 0.06
    # both fingers stopped part-way (on the bar); fully closed is ~0, fully open ~0.04 each
    return g[0] > 0.004 and -g[1] > 0.004 and (g[0] - g[1]) < 0.06


def run(api):
    env = api.env
    dr = env.drawer
    n = C.fixture_outward(dr)
    up = np.array([0.0, 0.0, 1.0])
    # attempt 0 uses the fixed order; retries (api.rng reseeded per attempt) shuffle the fallbacks
    order = [ANGLES[0]] + [ANGLES[1 + i] for i in (api.rng.permutation(len(ANGLES) - 1)
                                                   if api.rng.random() < 0.7 else range(len(ANGLES) - 1))]
    h0 = api.geom_pos(dr.handle_name)
    if abs((h0 - api.base_pos()) @ np.cross(up, n)) > 0.62:  # handle far to the side
        order.remove(ANGLES[1])
        order.insert(0, ANGLES[1])  # the shifted 30-deg yaw reaches furthest
    fridge_side = _blocked_by_fridge(api, h0)
    if fridge_side is not None:
        order = [SIDE, SIDE] + order
    home_p, home_q = api.eef_pos(), api.eef_quat()
    goal = dr.size[1] * 0.55 + 0.03  # slide travel for door state 1.0, plus margin
    k = 0
    first = True
    while k < 8 and not api.done:
        if not first:  # back to the start pose so every approach starts from the same arm posture
            back = api.eef_pos() + n * max(0.0, (home_p - api.eef_pos()) @ n)
            C.servo(api, back, None, steps=20, tol=0.03, grip=-1)
            C.servo(api, home_p, home_q, steps=60, tol=0.03, grip=-1, rot_tol=0.15)
        psi, phi, shift = order[k % len(order)]
        a, q, lat = _frame(api, dr, n, up, psi, phi)
        h = api.geom_pos(dr.handle_name) - lat * shift
        # pre-grasp in front of the handle, then slide the open fingers around the bar
        pre = h - a * 0.12 + up * 0.02
        side = order[k % len(order)] is SIDE
        if side:
            _side_path(api, h, q, fridge_side)
        C.servo(api, pre, q, steps=120 if first else 60, tol=0.02, grip=-1)
        out = (api.eef_pos() - pre) @ n
        if np.linalg.norm(api.eef_pos() - pre) > 0.1 and out > 0.03:
            # stalled: the start pose can be right in front of a neighbouring fridge / wall that
            # the straight line hits; back out, travel sideways/down at that depth, then go in
            C.servo(api, api.eef_pos() + n * 0.04, None, steps=15, tol=0.02, grip=-1)
            C.servo(api, pre + n * (out + 0.04), q, steps=80, tol=0.03, grip=-1)
            C.servo(api, pre, q, steps=60, tol=0.02, grip=-1)
        first = False
        C.servo(api, h - a * 0.08, q, steps=40, tol=0.01, grip=-1)
        tgt = h + a * 0.005
        C.servo(api, tgt, q, steps=40, tol=0.008, speed=0.5, grip=-1)
        for _ in range(2):  # integral correction of a residual offset (arm near its limits)
            e = api.eef_pos() - tgt
            if np.linalg.norm(e) < 0.008:
                break
            C.servo(api, tgt - np.clip(e, -0.03, 0.03), q, steps=12, tol=0.004, speed=0.4, grip=-1)
        api.gripper(True, 12)
        if not _holding(api, settle=True, width=side):  # missed: release, back off and try the next approach angle
            k += 1
            api.gripper(False, 6)
            C.servo(api, api.eef_pos() - a * 0.06, q, steps=20, tol=0.02, grip=-1)
            continue
        # pull along the slide axis; stop on success or if the bar slips out (then re-grasp,
        # the handle is now closer and easier to reach)
        while not api.done and _holding(api, width=side):
            rem = goal - _door_open_m(env, dr)
            tgt = api.eef_pos() + n * min(0.06, max(rem, 0.02))
            C.servo(api, tgt, None, steps=8, tol=0.005, speed=0.4, grip=1)  # wrist free while pulling
            if rem < 0.005:
                break
        if not api.done:  # slipped: re-grasp (next approach variant)
            k += 1
            api.gripper(False, 6)
            C.servo(api, api.eef_pos() - a * 0.06, q, steps=20, tol=0.02, grip=-1)
