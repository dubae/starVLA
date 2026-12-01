"""Shared helpers for the sink-faucet / sink-spout / stove-knob policies (grasp a part, turn it about its joint).

Only reads privileged state (joint anchors/axes, geom poses); the robot moves only through api.move_to/step.
"""
from __future__ import annotations

import os

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R


DBG = bool(os.environ.get("SSDBG"))


def dbg(*a):
    if DBG:
        print("[dbg]", *a, flush=True)


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def grasp_quat(approach, finger, ref_quat, q7=None, dq7=0.0):
    """eef orientation (xyzw) with local z = approach and local y = +-finger.

    Without q7: the sign closest to ref_quat. With q7 (current wrist joint 7 angle): the sign whose estimated
    joint-7 angle after the planned extra wrist twist dq7 stays farthest from the +-2.9 rad limit."""
    z = unit(approach)
    y = unit(np.asarray(finger, float) - np.dot(finger, z) * z)
    best, best_score = None, 1e9
    for s in (1, -1):
        ys = s * y
        m = np.stack([np.cross(ys, z), ys, z], axis=1)
        q = R.from_matrix(m)
        rel = q * R.from_quat(ref_quat).inv()
        score = rel.magnitude()
        if q7 is not None:
            x, y_, zz, w = rel.as_quat()
            tw = 2 * np.arctan2(float(np.dot([x, y_, zz], z)), w)  # twist of rel about the approach axis
            tw = (tw + np.pi) % (2 * np.pi) - np.pi
            q7e = q7 + tw
            score = abs(q7e + dq7) + 0.2 * score
        if score < best_score:
            best, best_score = q.as_quat(), score
    return best


def joint_info(api, jname):
    m, d = api.sim.model, api.sim.data
    jid = m.joint_name2id(jname)
    return dict(jid=jid, qadr=m.jnt_qposadr[jid], anchor=np.array(d.xanchor[jid]), axis=unit(d.xaxis[jid]),
                body=m.jnt_bodyid[jid])


def joint_q(api, jname):
    m = api.sim.model
    return float(api.sim.data.qpos[m.jnt_qposadr[m.joint_name2id(jname)]])


def geom_frame(api, gname):
    m, d = api.sim.model, api.sim.data
    gid = m.geom_name2id(gname)
    return np.array(d.geom_xpos[gid]), np.array(d.geom_xmat[gid]).reshape(3, 3), np.array(m.geom_size[gid])


def body_col_geoms(api, body):
    m = api.sim.model
    return [i for i in range(m.ngeom) if m.geom_bodyid[i] == body and m.geom_contype[i] != 0]


def geom_corners(api, gid):
    """Approximate surface sample points of a geom (box corners / cylinder rim points), world frame."""
    m, d = api.sim.model, api.sim.data
    c, M, s = np.array(d.geom_xpos[gid]), np.array(d.geom_xmat[gid]).reshape(3, 3), m.geom_size[gid]
    t = m.geom_type[gid]
    pts = []
    if t == 6:  # box: surface grid (corners included), ~2 cm spacing along long sides
        axes = [np.linspace(-1, 1, int(min(11, max(2, np.ceil(2 * s[i] / 0.02) + 1)))) for i in range(3)]
        for sx in axes[0]:
            for sy in axes[1]:
                for sz in axes[2]:
                    if max(abs(sx), abs(sy), abs(sz)) == 1:
                        pts.append(c + M @ (np.array([sx, sy, sz]) * s))
    elif t in (5, 3):  # cylinder / capsule: rim circles along the length
        for ang in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            for sz in np.linspace(-1, 1, int(min(11, max(2, np.ceil(2 * s[1] / 0.02) + 1)))):
                pts.append(c + M @ np.array([s[0] * np.cos(ang), s[0] * np.sin(ang), sz * s[1]]))
    else:
        pts.append(c)
    return np.array(pts)


def turn_grasped(api, anchor, axis, dtheta, jname=None, q_target=None, step_rad=0.07, sub_steps=6,
                 extra=0.25, grip=1.0, done_fn=None):
    """Rotate the grasped part about (anchor, axis) by dtheta, moving eef pose rigidly with it.

    Keeps going (up to `extra` rad beyond) until done_fn() is True or the joint reaches q_target.
    """
    p0, q0 = api.eef_pos(), R.from_quat(api.eef_quat())
    sgn = np.sign(dtheta) if dtheta != 0 else 1.0
    total = abs(dtheta) + extra
    n = int(np.ceil(total / step_rad))
    for k in range(1, n + 1):
        th = sgn * min(k * step_rad, total)
        rot = R.from_rotvec(axis * th)
        pos = anchor + rot.apply(p0 - anchor)
        quat = (rot * q0).as_quat()
        api.move_to(pos, quat, grip=grip, pos_tol=0.004, rot_tol=0.02, max_steps=sub_steps, stop_on_success=True)
        if jname is not None and k % 3 == 0:
            dbg('turn k', k, 'q', round(joint_q(api, jname), 3), 'eef err', np.round(api.eef_pos() - pos, 3), robot_contacts(api))
        if api.done or (done_fn is not None and done_fn()):
            return True
        if jname is not None and q_target is not None and abs(k * step_rad) >= abs(dtheta):
            if sgn * (joint_q(api, jname) - q_target) >= 0:
                return True
    return False


def all_contacts(api):
    m, d = api.sim.model, api.sim.data
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        n = [str(m.geom_id2name(g) or g) for g in (c.geom1, c.geom2)]
        if 'gripper0' not in n[0] + n[1]:
            out.append(f"{n[0]}|{n[1]}")
    return out


def robot_contacts(api):
    m, d = api.sim.model, api.sim.data
    cs = set()
    for i in range(d.ncon):
        c = d.contact[i]
        n = [str(m.geom_id2name(g) or g) for g in (c.geom1, c.geom2)]
        b = [str(m.body_id2name(m.geom_bodyid[g])) for g in (c.geom1, c.geom2)]
        if ('robot0' in b[0] + b[1] or 'gripper0' in b[0] + b[1] or 'handle' in b[0] + b[1] or 'spout' in b[0] + b[1]
                or 'knob' in n[0] + n[1]) and not ('robot0' in b[0] and 'robot0' in b[1]):
            cs.add(f"{n[0]}|{n[1]}")
    return sorted(cs)[:6]


def servo_step(api, pos, quat, grip=None, gain=1.0, max_speed=1.0):
    """Exactly one env step towards a world pose (like one iteration of api.move_to)."""
    dp = np.asarray(pos, float) - api.eef_pos()
    rv = (R.from_quat(quat) * R.from_quat(api.eef_quat()).inv()).as_rotvec()
    a_pos = np.clip(gain * api.world_to_base(dp) / 0.05, -max_speed, max_speed)
    a_rot = np.clip(gain * api.world_to_base(rv) / 0.5, -max_speed, max_speed)
    api.step(a_pos, a_rot, grip)


def finger_clearance(api, grasp, approach, finger, half_open=0.04, back=0.12, tip=0.012, hand_half=0.095,
                     hand_depth=0.03):
    """Free-travel margin (m) for the open gripper moving along `approach` into the grasp: rays (collision geoms
    only) for both fingertips and both ends of the hand (Panda hand is ~0.2 m wide along the finger axis).
    Negative = something is in the way."""
    m, d = api.sim.model._model, api.sim.data._data
    a, f = unit(approach), unit(finger)
    side = unit(np.cross(a, f))
    grp = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    gid = np.zeros(1, dtype=np.int32)
    margin = 1.0
    rays = [(sg * off, w, back, back + tip) for off in (half_open, half_open + 0.008) for sg in (-1, 1)
            for w in (-0.01, 0.0, 0.01)]
    # the hand body (and wrist above it): long rays from further back
    hb = 0.30
    rays += [(o, w, hb, hb - hand_depth) for o in (-hand_half, -0.05, 0.0, 0.05, hand_half) for w in (-0.045, 0.0, 0.045)
             if abs(o) > 0.0 or w != 0.0]
    for o, w, bk, need in rays:
        p0 = grasp + o * f + w * side - a * bk
        dist = mujoco.mj_ray(m, d, p0, a, grp, 1, -1, gid)
        if dist >= 0:
            margin = min(margin, dist - need)
    return margin


def turn_tracking(api, anchor, axis, jname, q_target, lead=0.12, max_steps=200, grip=1.0, tol=0.03, wrap=False, gain=3.0, rot_frac=1.0, lead_dist=0.015):
    """Self-paced turn of a grasped part: command the eef pose of (actual joint angle + lead) until q_target."""
    p0, r0 = api.eef_pos(), R.from_quat(api.eef_quat())
    qs = joint_q(api, jname)
    rr = np.linalg.norm(_radial(p0, anchor, axis))
    lead = max(lead, min(lead_dist / max(rr, 1e-3), 0.8))
    dbg('track start q', round(qs, 3), 'tgt', q_target, 'rr', round(rr, 3), 'lead', round(lead, 2), 'p0-anchor', np.round(p0 - anchor, 3), 'axis', np.round(axis, 2))

    def err(q):
        e = q_target - q
        return (e + np.pi) % (2 * np.pi) - np.pi if wrap else e

    sgn = np.sign(err(qs)) or 1.0
    t0 = api.t
    stall, best = 0, abs(err(qs))
    while api.t - t0 < max_steps and not api.done:
        q = joint_q(api, jname)
        e = err(q)
        if sgn * e <= tol:
            return True
        th = (q - qs) + sgn * min(lead, abs(e) + 0.05)
        if wrap:
            th = (th + np.pi) % (2 * np.pi) - np.pi
        rot = R.from_rotvec(axis * th)
        servo_step(api, anchor + rot.apply(p0 - anchor), (R.from_rotvec(axis * rot_frac * ((q - qs) + np.clip(th - (q - qs), -0.15, 0.15))) * r0).as_quat(), grip=grip,
                   gain=gain)
        if (api.t - t0) % 12 == 0:
            hc = [c for c in all_contacts(api) if 'handle' in c or 'knob' in c or 'spout' in c]
            dbg('track t', api.t, 'q', round(q, 3), 'jpos', np.round(api.obs['robot0_joint_pos'], 2), hc[:4], 'eef err', np.round(api.eef_pos() - (anchor + rot.apply(p0 - anchor)), 3), robot_contacts(api))
        if abs(e) < best - 0.005:
            best, stall = abs(e), 0
        else:
            stall += 1
            if stall > 40:
                dbg('track stalled at q', round(q, 3))
                return False
    return api.done


def approach_and_grasp(api, grasp_pos, quat, approach, pre=0.10, close_steps=10, lift_first=0.0, speed_in=0.5,
                       alt_quat=None, q7_after=0.0):
    """Go to a pre-grasp pose `pre` m back along -approach, move in, close the gripper.

    If alt_quat is given (the same grasp flipped 180 deg about the approach axis) and the pre-grasp pose ends
    up unreached or with wrist joint 7 too close to its limit for the planned twist q7_after, switch to it."""
    approach = unit(approach)
    if lift_first > 0:
        api.move_by([0, 0, lift_first], grip=-1.0, max_steps=40)
    pre_pos = grasp_pos - approach * pre
    ok = api.move_to(pre_pos, quat, grip=-1.0, pos_tol=0.01, rot_tol=0.05, max_steps=80)
    if alt_quat is not None:
        q7 = float(api.obs["robot0_joint_pos"][6])
        perr = float(np.linalg.norm(api.eef_pos() - pre_pos))
        if perr > 0.02 or (q7_after is not None and abs(q7 + q7_after) > 2.7):
            dbg('switch to flipped grasp, q7', round(q7, 2), 'perr', round(perr, 3))
            quat = alt_quat
            api.move_to(pre_pos, quat, grip=-1.0, pos_tol=0.01, rot_tol=0.05, max_steps=80)
    dbg('pre tgt', np.round(pre_pos, 3), 'eef', np.round(api.eef_pos(), 3), 'rot err', round((R.from_quat(quat) * R.from_quat(api.eef_quat()).inv()).magnitude(), 3), 't', api.t, 'qpos', np.round(api.obs.get('robot0_joint_pos', np.zeros(1)), 2))
    api.move_to(grasp_pos, quat, grip=-1.0, pos_tol=0.006, rot_tol=0.04, max_steps=60, max_speed=speed_in)
    dbg('pre-close contacts', robot_contacts(api))
    api.gripper(True, close_steps)
    dbg('grasp tgt', np.round(grasp_pos, 3), 'eef', np.round(api.eef_pos(), 3), 'grip', np.round(api.gripper_qpos(), 3), 't', api.t)
    return quat


def release_and_back(api, approach, dist=0.08):
    api.gripper(False, 6)
    api.move_by(-unit(approach) * dist, grip=-1.0, max_steps=30)


# ---------------------------------------------------------------------------------------- stove
def stove_knob(api, turn_on: bool):
    env = api.env
    st, knob = env.stove, env.knob
    jname = f"{st.naming_prefix}knob_{knob}_joint"
    J = joint_info(api, jname)
    u = J["axis"]
    if abs(u[2]) > 0.7:
        approach0 = np.array([0, 0, -1.0])
    else:
        approach0 = unit(u - u[2] * np.array([0, 0, 1.0]))
        if np.dot(approach0, J["anchor"] - api.base_pos()) < 0:
            approach0 = -approach0
    approach = approach0
    sgn = None
    for cycle in range(3):  # grasp, twist; if the wrist runs out of range, let go and re-grasp
        c, M, s = geom_frame(api, f"{st.naming_prefix}knob_{knob}_main")
        # ridge: drop the box axis most aligned with the joint axis; finger closes across the thinner remaining one
        idx = [i for i in range(3) if i != int(np.argmax(np.abs(M.T @ u)))]
        # pinch the ridge across its long side (fits in the 8 cm opening, more torque, and keeps the open
        # fingers away from neighbouring knobs that sit beside the ridge); fall back to the thin side
        lng, thin = idx[int(np.argmax(s[idx]))], idx[int(np.argmin(s[idx]))]
        depth = float(api.rng.uniform(-0.004, 0.004))
        # ridge extent along the approach direction (how far in we can go before the knob body)
        ext = float(np.sum(np.abs(M.T @ approach0) * s))
        grasp = c + approach0 * (min(ext, 0.012) * 0.3 + depth)
        # pinch across the long side if it fits (more torque) unless the open fingers would hit something
        # (neighbouring knobs, the stove top slab, a pot handle); otherwise across the thin side
        cands = ([M[:, lng]] if 2 * s[lng] < 0.06 else []) + [M[:, thin]]
        appr = [approach0]
        if abs(u[2]) > 0.7:  # top knob: may come in tilted from the robot side (pot handles above the knob)
            fwd = J["anchor"] - api.base_pos(); fwd[2] = 0.0; fwd = unit(fwd)
            lat = np.cross(np.array([0, 0, 1.0]), fwd)
            appr += [unit(-np.cos(np.radians(a)) * np.array([0, 0, 1.0]) + np.sin(np.radians(a)) * h)
                     for a in (30, 50) for h in (fwd, unit(fwd + lat), unit(fwd - lat))]
        best = None
        for ia, ap in enumerate(appr):
            for i_f, f in enumerate(cands):
                if abs(np.dot(unit(f), ap)) > 0.5:
                    continue
                cl = finger_clearance(api, grasp, ap, f)
                dbg("  cand", ia, i_f, "f", np.round(unit(f), 2), "cl", round(cl, 3))
                sc = min(cl, 0.0) - 0.001 * i_f - 0.002 * ia
                if best is None or sc > best[0]:
                    best = (sc, ap, f, cl)
        _, approach, finger, cl = best
        if not turn_on and abs(u[2]) < 0.7:
            # front-panel knob, turning off: pinch with horizontal fingers; closing them on the tilted ridge
            # already squeezes it back towards upright (= off), the wrist twist then finishes it
            approach = approach0
            finger = np.cross(approach0, np.array([0, 0, 1.0]))
        dbg('knob clearance', round(cl, 3), 'approach', np.round(approach, 2))
        q = joint_q(api, jname)
        qw = (q + np.pi) % (2 * np.pi) - np.pi  # [-pi, pi)
        ua = float(np.dot(u, approach))  # knob rotation -> wrist twist about the approach axis
        q7 = float(api.obs["robot0_joint_pos"][6])
        dq7 = 0.0 if turn_on else -qw * ua
        if abs(approach[2]) < 0.5:  # front-panel knob: grasp slightly high so the lower finger clears the ledge
            grasp = grasp + unit(finger) * np.sign(finger[2] or 1.0) * 0.008
        quat = grasp_quat(approach, finger, api.eef_quat())
        alt = (R.from_quat(quat) * R.from_rotvec([0, 0, np.pi])).as_quat()
        approach_and_grasp(api, grasp, quat, approach, pre=0.10, alt_quat=alt, q7_after=None if turn_on else dq7)
        q = joint_q(api, jname)
        qw = (q + np.pi) % (2 * np.pi) - np.pi
        if not turn_on and abs(qw) < 0.3:
            release_and_back(api, approach, 0.06)
            if api.done:
                return
        if turn_on:
            q7 = float(api.obs["robot0_joint_pos"][6])
            if sgn is None:
                sgn = (1.0 if api.rng.random() < 0.5 else -1.0) if abs(q7) < 0.5 else -np.sign(q7 * ua)
            dth, extra = sgn * 0.75, 0.3
        else:
            dth, extra = -qw, 0.15
        dbg("knob twist from q", round(joint_q(api, jname), 3), "dth", round(dth, 2), "u", np.round(u, 2))
        turn_grasped(api, J["anchor"], u, dth, step_rad=0.08, sub_steps=6, extra=extra, jname=jname)
        release_and_back(api, approach, 0.06)
        if api.done:
            return
        dbg('knob cycle', cycle, 'q', round(joint_q(api, jname), 3))


# ----------------------------------------------------------------------------------------- sink
def _radial(p, anchor, axis):
    v = p - anchor
    return v - np.dot(v, axis) * axis


def part_tip(api, body, anchor, axis):
    """(tip point, gid) of the collision geom sample farthest from the joint axis."""
    best = (None, None, -1.0)
    for g in body_col_geoms(api, body):
        for pt in geom_corners(api, g):
            r = np.linalg.norm(_radial(pt, anchor, axis))
            if r > best[2]:
                best = (pt, g, r)
    return best


def sink_handle(api, turn_on: bool):
    env = api.env
    sink = env.sink
    jname = f"{sink.naming_prefix}handle_joint"
    J = joint_info(api, jname)
    u = J["axis"]
    tip, gid, r_tip = part_tip(api, J["body"], J["anchor"], u)
    rhat = unit(_radial(tip, J["anchor"], u))
    # grasp a bit inward from the lever tip, centred on the lever's mid-plane
    m, d = api.sim.model, api.sim.data
    c = np.array(d.geom_xpos[gid])
    t = m.geom_type[gid]
    M = np.array(d.geom_xmat[gid]).reshape(3, 3)
    sz = m.geom_size[gid]
    if t == 6:  # box lever: long centre line
        k = int(np.argmax(sz)); half = sz[k]
    else:  # cylinder/capsule stick: local z
        k = 2; half = sz[1]
    L = M[:, k] * np.sign(np.dot(M[:, k], tip - c) or 1.0)
    inward = min(0.025, 0.6 * half) + float(api.rng.uniform(-0.004, 0.006))
    gp = c + L * max(half - inward, 0.0)
    approach = np.array([0, 0, -1.0])
    q = joint_q(api, jname)
    tgt = 0.50 if turn_on else 0.10
    L0 = R.from_rotvec(-u * joint_q(api, jname)).apply(L)  # lever direction at the closed position
    if abs(L0[2]) < 0.6:  # flat lever (long axis roughly horizontal)
        # flat box lever: grasp it (pinch across its width) and drag it along its arc (eef orientation fixed)
        finger = M[:, int(np.argsort(sz)[1])]
        # tilt the approach forward (away from the robot) so the elbow stays low (wall cabinets above sinks)
        fwd = J["anchor"] - api.base_pos(); fwd[2] = 0.0
        fwd = unit(fwd - np.dot(fwd, finger) * unit(finger))
        pitch = np.radians(35 + float(api.rng.uniform(-5, 5)))
        approach = unit(-np.cos(pitch) * np.array([0, 0, 1.0]) + np.sin(pitch) * fwd)
        quat = grasp_quat(approach, finger, api.eef_quat())
        dbg('lever tip', np.round(tip, 3), 'gp', np.round(gp, 3))
        approach_and_grasp(api, gp, quat, approach, pre=0.08)
        turn_tracking(api, J["anchor"], u, jname, tgt, rot_frac=0.0, lead_dist=0.015)
    else:
        # stick handle (short lever pointing up, turning sideways). The spout usually arches over one side of
        # it, so the hand comes in tilted from the free side. Motion towards the free side: grasp and pull;
        # motion towards the spout side: push with the closed fingers from the free side.
        zhat = np.array([0, 0, 1.0])
        s_h = unit(np.cross(u, unit(_radial(gp, J["anchor"], u))))
        s_h = unit(s_h - s_h[2] * zhat)
        sp_body = api.sim.model.joint_name2id(f"{sink.naming_prefix}spout_joint")
        sp_body = api.sim.model.jnt_bodyid[sp_body]
        side = 0.0
        for g in body_col_geoms(api, sp_body):
            for pt in geom_corners(api, g):
                dv = pt - gp
                if np.linalg.norm(dv[:2]) < 0.15:
                    side += np.dot(dv, s_h) / (np.linalg.norm(dv) + 0.02)
        free = -s_h if side > 0 else s_h  # horizontal direction away from the spout
        mv = np.sign(tgt - q) * s_h
        # come in from the robot side, nearly horizontal, under the arched spout; fingers straddle the stick
        # along its motion direction (caging it), shifted towards the free side to clear the spout column
        fwd = J["anchor"] - api.base_pos(); fwd[2] = 0.0
        fwd = unit(fwd - np.dot(fwd, s_h) * s_h)
        pitch = np.radians(15 + float(api.rng.uniform(-5, 5)))
        approach = unit(np.cos(pitch) * fwd - np.sin(pitch) * zhat)
        t3 = unit(np.cross(u, unit(_radial(gp, J["anchor"], u))))  # full 3-D motion direction of the stick
        quat = grasp_quat(approach, s_h, api.eef_quat())
        radial = unit(_radial(gp, J["anchor"], u))
        if turn_on:
            # cage the stick (fingers along its motion direction), eef shifted 2 cm to the free side to clear
            # the spout column; close, then turn rigidly with it
            gpo = gp + free * 0.02
            g = -1.0
        else:
            # open handle leans to the free side: push it back with the closed fingers (fingers along the
            # stick, so the wide hand does not swing into the spout column)
            mv3 = np.sign(tgt - q) * t3
            halfw = float(np.max(np.abs((geom_corners(api, gid) - c) @ mv3)))
            gpo = gp - mv3 * (halfw + 0.013)
            quat = grasp_quat(approach, radial, api.eef_quat())
            g = 1.0
            api.gripper(True, 6)
        dbg("stick", "cage" if g < 0 else "push", np.round(gpo, 3), "free", np.round(free, 2))
        api.move_to(gpo - approach * 0.30 + zhat * 0.02, quat, grip=g, pos_tol=0.02, rot_tol=0.08, max_steps=100)
        api.move_to(gpo - approach * 0.06, quat, grip=g, pos_tol=0.01, rot_tol=0.05, max_steps=60)
        api.move_to(gpo, quat, grip=g, pos_tol=0.006, rot_tol=0.04, max_steps=50, max_speed=0.5)
        dbg('at gpo', np.round(api.eef_pos(), 3), robot_contacts(api))
        if g < 0:
            api.gripper(True, 10)
        turn_tracking(api, J["anchor"], u, jname, tgt, rot_frac=1.0, lead_dist=0.045 if g < 0 else 0.025)
    if api.done:
        release_and_back(api, approach, 0.06)


def _spout_push(api, J, jname, tgt, rhat, t_dir, r_tip, gid, cycle):
    """One side push of the spout end with the closed fingers, hand coming in nearly horizontally from the robot
    side (used when wall cabinets leave no room to grasp the spout arm from above)."""
    u, zhat = J["axis"], np.array([0, 0, 1.0])
    q = (joint_q(api, jname) + np.pi) % (2 * np.pi) - np.pi
    mv = np.sign(tgt - q) * t_dir
    inward = 0.03 + 0.015 * cycle + float(api.rng.uniform(-0.005, 0.005))
    c = np.array(api.sim.data.geom_xpos[gid])
    cpt = J["anchor"] + np.dot(c - J["anchor"], u) * u + rhat * (r_tip - inward)
    zs = [pt[2] for g in body_col_geoms(api, J["body"]) for pt in geom_corners(api, g)
          if abs(np.dot(pt - cpt, rhat)) < 0.015 and abs(np.dot(pt - cpt, t_dir)) < 0.04]
    if zs:  # push at the middle height of the spout section at that radius
        cpt[2] = 0.5 * (min(zs) + max(zs))
    halfw = 0.01
    for g in body_col_geoms(api, J["body"]):
        for pt in geom_corners(api, g):
            dv = pt - cpt
            if abs(np.dot(dv, rhat)) < 0.03 and abs(dv[2]) < 0.06:
                halfw = max(halfw, min(abs(float(np.dot(dv, t_dir))), 0.05))
    start = cpt - mv * (halfw + 0.02)
    fwd = cpt - api.base_pos(); fwd[2] = 0.0
    fwd = unit(fwd - np.dot(fwd, mv) * mv)
    pitch = np.radians(10 + float(api.rng.uniform(-5, 5)))
    approach = unit(np.cos(pitch) * fwd - np.sin(pitch) * zhat)
    quat = grasp_quat(approach, zhat, api.eef_quat())
    dbg('spout push start', np.round(start, 3))
    api.gripper(True, 4)
    api.move_by(zhat * 0.04, grip=1.0, max_steps=15)
    api.move_to(start - approach * 0.25 + zhat * 0.02, quat, grip=1.0, pos_tol=0.02, rot_tol=0.08, max_steps=100)
    api.move_to(start - approach * 0.03, quat, grip=1.0, pos_tol=0.01, rot_tol=0.05, max_steps=60)
    api.move_to(start, quat, grip=1.0, pos_tol=0.006, rot_tol=0.04, max_steps=40, max_speed=0.5)
    dbg('push at', np.round(api.eef_pos(), 3), 'mv', np.round(mv, 2), 'cpt', np.round(cpt, 3), robot_contacts(api))
    turn_tracking(api, J["anchor"], u, jname, tgt, rot_frac=0.0, lead_dist=0.03, wrap=True, max_steps=200, tol=0.15)
    api.move_by(-approach * 0.06 + zhat * 0.03, grip=1.0, max_steps=25)


def sink_spout(api):
    """Swing the spout sideways: grasp its arm from above near the free end (fingers straddling it along the
    swing direction, so a top-down wrist twist follows the vertical spout joint) and turn it."""
    env = api.env
    sink = env.sink
    jname = f"{sink.naming_prefix}spout_joint"
    J = joint_info(api, jname)
    u = J["axis"]
    zhat = np.array([0, 0, 1.0])
    down = -zhat
    tgt = (-1.0 if env.behavior == "left" else 1.0) * (0.85 + float(api.rng.uniform(-0.1, 0.1)))
    for cycle in range(3):
        tip, gid, r_tip = part_tip(api, J["body"], J["anchor"], u)
        rhat = unit(_radial(tip, J["anchor"], u))
        t_dir = unit(np.cross(u, rhat))
        geoms = body_col_geoms(api, J["body"])
        pts = np.concatenate([geom_corners(api, g) for g in geoms])
        best = None
        for inward in (0.03, 0.045, 0.06, 0.08, 0.10):
            r_g = r_tip - inward - float(api.rng.uniform(0, 0.008))
            xy = J["anchor"] + rhat * r_g
            near = [p_ for p_ in pts if abs(np.dot(p_ - xy, rhat)) < 0.02 and abs(np.dot(p_ - xy, t_dir)) < 0.04]
            if not near:
                continue
            top = max(p_[2] for p_ in near)
            gp = np.array([xy[0], xy[1], top - 0.008])
            cl = finger_clearance(api, gp, down, t_dir)
            sc = min(cl, 0.0) - 0.0005 * inward
            if best is None or sc > best[0]:
                best = (sc, gp, cl, inward)
        if best is None:
            return
        _, gp, cl, inward = best
        dbg('spout cage clearance', round(cl, 3))
        if cl < -0.005 or (cycle > 0 and (cycle + int(cl < 0)) % 2 == 1):
            _spout_push(api, J, jname, tgt, rhat, t_dir, r_tip, gid, cycle)
            if api.done:
                return
            continue
        q = (joint_q(api, jname) + np.pi) % (2 * np.pi) - np.pi
        q7 = float(api.obs["robot0_joint_pos"][6])
        quat = grasp_quat(down, t_dir, api.eef_quat())
        alt = (R.from_quat(quat) * R.from_rotvec([0, 0, np.pi])).as_quat()
        dbg('spout grasp', np.round(gp, 3), 'clear', round(cl, 3), 'inward', inward, 'q', round(q, 3), 'tgt', round(tgt, 2))
        approach_and_grasp(api, gp, quat, down, pre=0.08, alt_quat=alt, q7_after=(tgt - q) * float(np.dot(u, down)))
        turn_tracking(api, J["anchor"], u, jname, tgt, rot_frac=1.0, lead_dist=0.03, wrap=True, max_steps=200, tol=0.15)
        release_and_back(api, down, 0.06)
        if api.done:
            return
        dbg('spout cycle', cycle, 'q', round(joint_q(api, jname), 3))
