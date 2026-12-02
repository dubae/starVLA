"""Stove-knob policy (TurnOnStove / TurnOffStove): push the knob ridge round with the closed fingertips.

Instead of pinching and twisting the knob with the wrist (which runs the wrist / elbow into joint limits on the
low front-panel knobs and needs the fingers to fit between neighbouring knobs), the closed fingertips are placed
beside one end of the ridge and moved round the knob axis, always a little ahead of the ridge, so the ridge is
pushed round. The eef orientation stays fixed during the push (no wrist twist).

Only reads privileged state (joint anchor/axis, ridge geom pose); the robot moves only through api.step/move_to.
"""
from __future__ import annotations

import os

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

DBG = bool(os.environ.get("SSDBG"))
SETTLE = os.environ.get("ST_SETTLE", "0") == "1"
FLAT = os.environ.get("ST_FLAT", "1") == "1"
STAGE = os.environ.get("ST_STAGE", "1") == "1"
AP_OUT = float(os.environ.get("ST_APO", "0.2"))
AP_Z = float(os.environ.get("ST_APZ", "0.7"))
VIA = os.environ.get("ST_VIA", "0") == "1"
STAGE_OUT = float(os.environ.get("ST_SO", "0.08"))
STAGE_UP = float(os.environ.get("ST_SU", "0.08"))
UP = np.array([0, 0, 1.0])


def dbg(*a):
    if DBG:
        print("[dbg]", *a, flush=True)


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def joint_q(api, jname):
    m = api.sim.model
    return float(api.sim.data.qpos[m.jnt_qposadr[m.joint_name2id(jname)]])


def wrap(q):
    return (q + np.pi) % (2 * np.pi) - np.pi


def servo_step(api, pos, quat, grip=None, gain=1.0, max_speed=1.0):
    dp = np.asarray(pos, float) - api.eef_pos()
    rv = (R.from_quat(quat) * R.from_quat(api.eef_quat()).inv()).as_rotvec()
    a_pos = np.clip(gain * api.world_to_base(dp) / 0.05, -max_speed, max_speed)
    a_rot = np.clip(gain * api.world_to_base(rv) / 0.5, -max_speed, max_speed)
    api.step(a_pos, a_rot, grip)


def look_quat(approach, finger, ref_quat):
    """eef orientation (xyzw): local z = approach, local y = +-finger (sign closest to ref_quat)."""
    z = unit(approach)
    y = unit(np.asarray(finger, float) - np.dot(finger, z) * z)
    best = None
    for s in (1, -1):
        m = np.stack([np.cross(s * y, z), s * y, z], axis=1)
        q = R.from_matrix(m)
        d = (q * R.from_quat(ref_quat).inv()).magnitude()
        if best is None or d < best[0]:
            best = (d, q.as_quat())
    return best[1]


def robot_contacts(api):
    m, d = api.sim.model, api.sim.data
    cs = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b = [str(m.body_id2name(m.geom_bodyid[g])) for g in (c.geom1, c.geom2)]
        n = [str(m.geom_id2name(g) or g) for g in (c.geom1, c.geom2)]
        r = ['robot0' in x or 'gripper0' in x for x in b]
        if r[0] != r[1]:
            cs.add(f"{n[0]}|{n[1]}")
    return sorted(cs)[:5]


class Knob:
    def __init__(self, api):
        env = api.env
        self.api = api
        st = env.stove
        self.jname = f"{st.naming_prefix}knob_{env.knob}_joint"
        self.gname = f"{st.naming_prefix}knob_{env.knob}_main"
        m, d = api.sim.model, api.sim.data
        jid = m.joint_name2id(self.jname)
        self.anchor = np.array(d.xanchor[jid])
        self.u = unit(d.xaxis[jid])
        self.top = abs(self.u[2]) > 0.7
        # outward axis direction: towards the robot for a front-panel knob, up for a top knob
        if self.top:
            self.out = UP.copy()
        else:
            o = self.u - self.u[2] * UP
            self.out = unit(o if np.dot(o, api.base_pos() - self.anchor) > 0 else -o)
        self.gid = m.geom_name2id(self.gname)
        s = np.array(m.geom_size[self.gid])
        M = self.frame()[1]
        ia = int(np.argmax(np.abs(M.T @ self.u)))
        rest = [i for i in range(3) if i != ia]
        self.ilong = rest[int(np.argmax(s[rest]))]
        self.ithin = rest[int(np.argmin(s[rest]))]
        self.half_len, self.half_thin, self.half_depth = s[self.ilong], s[self.ithin], s[ia]

    def frame(self):
        d = self.api.sim.data
        return np.array(d.geom_xpos[self.gid]), np.array(d.geom_xmat[self.gid]).reshape(3, 3)

    def q(self):
        return joint_q(self.api, self.jname)

    def ridge(self):
        """ridge centre and unit long direction (perpendicular to the axis)."""
        c, M = self.frame()
        dl = M[:, self.ilong]
        dl = unit(dl - np.dot(dl, self.u) * self.u)
        return c, dl


class ArmPlanner:
    """Joint-space reach planning on a scratch copy of the model data (the sim state is only read).

    The OSC controller only follows the eef pose and the arm posture depends on the path; for the low front-panel
    knobs the direct path folds the elbow into its limit. We solve IK for a collision-free posture, then command
    the eef along the forward kinematics of a straight joint-space path to it, which leads the arm into that
    posture."""

    def __init__(self, api):
        self.api = api
        rob = api.robot
        m = api.sim.model._model
        self.m, self.d0 = m, api.sim.data._data
        jids = [m.joint(n).id for n in rob.robot_joints]
        self.qa = np.array([m.jnt_qposadr[j] for j in jids])
        self.da = np.array([m.jnt_dofadr[j] for j in jids])
        self.lo, self.hi = m.jnt_range[jids, 0], m.jnt_range[jids, 1]
        sid = rob.eef_site_id
        self.sid = sid["right"] if isinstance(sid, dict) else sid
        self.d2 = mujoco.MjData(m)
        pc = getattr(rob, "part_controllers", None)
        ctrl = pc["right"] if pc else rob.controller
        self.q_home = np.array(ctrl.initial_joint, float)
        self.off = R.from_matrix(self.d0.site_xmat[self.sid].reshape(3, 3)).inv() * R.from_quat(api.eef_quat())

    def q_now(self):
        return self.d0.qpos[self.qa].copy()

    def fk(self, q):
        d2 = self.d2
        d2.qpos[:] = self.d0.qpos
        d2.qpos[self.qa] = q
        mujoco.mj_kinematics(self.m, d2)
        return d2.site_xpos[self.sid].copy(), R.from_matrix(d2.site_xmat[self.sid].reshape(3, 3)) * self.off

    def ik(self, q, pos, rot, iters=100):
        m, d2 = self.m, self.d2
        for _ in range(iters):
            p, Rc = self.fk(q)
            e = np.r_[pos - p, (rot * Rc.inv()).as_rotvec()]
            if np.linalg.norm(e[:3]) < 0.003 and np.linalg.norm(e[3:]) < 0.03:
                return q, True
            mujoco.mj_comPos(m, d2)
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d2, jp, jr, self.sid)
            J = np.r_[jp[:, self.da], jr[:, self.da]]
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e), self.lo + 0.05, self.hi - 0.05)
        return q, False

    def jac(self, q):
        m, d2 = self.m, self.d2
        self.fk(q)
        mujoco.mj_comPos(m, d2)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d2, jp, jr, self.sid)
        return np.r_[jp[:, self.da], jr[:, self.da]]

    def settle(self, q, pos, rot, iters=60):
        """Emulate the OSC null-space pull towards the home posture with the eef held at (pos, rot)."""
        for _ in range(iters):
            J = self.jac(q)
            N = np.eye(7) - np.linalg.pinv(J) @ J
            q = np.clip(q + N @ (0.1 * (self.q_home - q)), self.lo + 0.02, self.hi - 0.02)
            q, _ = self.ik(q, pos, rot, iters=3)
        return q

    def n_collisions(self, q, ignore=()):
        m, d2 = self.m, self.d2
        d2.qpos[:] = self.d0.qpos
        d2.qpos[self.qa] = q
        mujoco.mj_forward(m, d2)
        n = 0
        for i in range(d2.ncon):
            c = d2.contact[i]
            if c.dist > -0.001 or c.geom1 in ignore or c.geom2 in ignore:
                continue
            b = [m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2)]
            r = ['robot0' in x or 'gripper0' in x for x in b]
            if r[0] != r[1]:
                n += 1
        return n

    def search(self, pose_fn, sample_ap, trials=300, offsets_fn=None, ignore=()):
        """pose_fn(ap) -> (pos, quat); sample_ap(rng) -> approach or None. Returns (q, ap, pos, quat) or None."""
        rng = self.api.rng
        q0 = self.q_now()
        best = None
        for t in range(trials):
            ap = sample_ap(rng)
            if ap is None:
                continue
            pos, quat = pose_fn(ap)
            q, ok = self.ik(q0 + rng.normal(scale=0.8, size=7) * (t % 4 > 0), pos, R.from_quat(quat))
            if not ok:
                continue
            if SETTLE:
                q = self.settle(q, pos, R.from_quat(quat))
            p_, R_ = self.fk(q)
            if np.linalg.norm(p_ - pos) > 0.006 or (R.from_quat(quat) * R_.inv()).magnitude() > 0.06:
                continue
            lim = float(np.min(np.minimum(q - self.lo, self.hi - q)))
            if lim < 0.08:
                continue
            if offsets_fn is not None:
                nb = 0
                for off in offsets_fn(ap):
                    q2, _ = self.ik(q.copy(), pos + off, R.from_quat(quat), iters=15)
                    nb += self.n_collisions(q2, ignore)
                    if nb:
                        break
                if nb:
                    continue
            for path in self.paths(q0, q):
                bad, prev = 0, q0
                for w in path:
                    bad += sum(self.n_collisions(prev + a * (w - prev)) for a in np.linspace(0.1, 1, 10))
                    prev = w
                cost = sum(np.abs(b - a).max() for a, b in zip([q0] + path[:-1], path)) + 0.5 * bad
                if best is None or cost < best[0]:
                    best = (cost, path, ap, pos, quat)
        dbg('plan best', None if best is None else (round(best[0], 2), len(best[1]), np.round(best[1][-1], 2)))
        return None if best is None else best[1:]

    def paths(self, q0, q):
        """Candidate joint paths to q: straight, or via the goal posture with the shoulder/elbow pitch (q2, q4)
        kept at their current values (re-orients the arm away from the stove first, then lowers it)."""
        out = [[q]]
        if VIA:
            qm = q.copy()
            qm[1], qm[3] = q0[1], q0[3]
            out.append([qm, q])
        return out

    def follow(self, path, back, step=0.04, settle=25):
        """Command the eef along FK of the joint path q_now -> waypoints (offset `back` m along -approach)."""
        api = self.api
        for q1 in path:
            q0 = self.q_now() if q1 is path[0] else prev
            n = int(np.ceil(np.abs(q1 - q0).max() / step))
            for i in range(1, n + 1):
                p, Rc = self.fk(q0 + (q1 - q0) * i / n)
                servo_step(api, p + back, Rc.as_quat(), grip=1.0)
            prev = q1
        for _ in range(settle):
            servo_step(api, p + back, Rc.as_quat(), grip=1.0)
            if np.linalg.norm(api.eef_pos() - p - back) < 0.004:
                break


def push_knob(api, K: Knob, s: float, end: float, done_fn, approach, finger_hint, r_frac=0.75, press=0.006,
              max_steps=220, clear=0.005, pusher_half=0.013, tip=0.004, plan=False):
    """Push one end (end=+-1 along the ridge long axis) of the ridge round the axis in direction s (+-1, about u).

    approach: eef pointing direction (unit, roughly -K.out). Returns True when done_fn() or success."""
    u = K.u
    c, dl = K.ridge()
    v0 = s * np.cross(u, end * dl)
    finger = np.cross(approach, v0) if finger_hint is None else finger_hint  # push with the narrow side
    quat = look_quat(approach, finger, api.eef_quat())

    def target(gap):
        c, dl = K.ridge()
        de = end * dl
        v = s * np.cross(u, de)  # direction the ridge end moves
        r = K.half_len * r_frac
        # depth: the outer part of the ridge (along the outward axis)
        return c + de * r - v * (K.half_thin + pusher_half + gap) + K.out * (K.half_depth * (0.3 if K.top else -0.2)) - unit(approach) * tip

    p_contact = target(clear)
    if plan:
        P = ArmPlanner(api)

        def sample_ap(rng):
            ap = unit(-K.out + rng.normal(scale=0.9, size=3))
            return ap if np.dot(ap, -K.out) > AP_OUT and -0.1 < np.dot(ap, v0) < 0.95 and abs(ap[2]) < AP_Z else None

        def pose_fn(ap):
            nonlocal approach
            approach = ap
            lat = np.cross(UP, K.out)
            if abs(np.dot(ap, lat)) < 0.7 and api.rng.random() < 0.6:
                f = lat  # hand spans sideways (clear of the ledges above/below the knob row)
            else:
                f = api.rng.normal(size=3)
                f = f - np.dot(f, ap) * ap
            return target(clear), look_quat(ap, f, api.eef_quat())

        lat = np.cross(UP, K.out)

        def offsets_fn(ap):  # pre-pose, push stroke, and a 1 cm safety margin around the contact pose
            return [-ap * 0.04, v0 * 0.015]

        res = P.search(pose_fn, sample_ap, offsets_fn=offsets_fn, ignore=(K.gid,))
        if res is None:
            res = P.search(pose_fn, sample_ap, trials=150)
        if res is None:
            return False
        qg, approach, p_contact, quat = res
        P.follow(qg, -unit(approach) * 0.04)
        api.move_to(p_contact - unit(approach) * 0.04, quat, grip=1.0, pos_tol=0.006, rot_tol=0.05, max_steps=40)
    else:
        pre = p_contact - unit(approach) * 0.06
        api.move_to(pre, quat, grip=1.0, pos_tol=0.012, rot_tol=0.06, max_steps=90)
    api.move_to(p_contact, quat, grip=1.0, pos_tol=0.005, rot_tol=0.05, max_steps=40, max_speed=0.5)
    dbg('push start q', round(K.q(), 3), 's', s, 'end', end, 'eef err', np.round(api.eef_pos() - p_contact, 3), 't', api.t,
        'jpos', np.round(api.obs['robot0_joint_pos'], 2), robot_contacts(api))
    t0, best, stall, extra, hist, lifted = api.t, None, False, 0.02, [], 0
    q0 = K.q()
    while api.t - t0 < max_steps:
        if api.done or done_fn():
            return True
        tgt = target(-(press + extra))
        servo_step(api, tgt, quat, grip=1.0, gain=1.0, max_speed=1.0)
        prog = s * (K.q() - q0)
        hist.append(prog)
        lifted = lifted + 1 if np.dot(api.eef_pos() - tgt, -unit(approach)) > 0.012 else 0
        if prog > (best if best is not None else -1e9) + 0.003:
            best = prog
            extra = max(0.02, extra - 0.001)
        else:
            extra = min(extra + 0.002, 0.05)
        stall = len(hist) > 40 and hist[-1] - hist[-41] < 0.03
        if lifted > 6 and len(hist) > 10 and hist[-1] - hist[-11] < 0.01:
            dbg(' push lifted off q', round(K.q(), 3), robot_contacts(api))
            break
        if (api.t - t0) % 10 == 0:
            dbg(' push t', api.t, 'q', round(K.q(), 3), 'eef err', np.round(api.eef_pos() - tgt, 3), 'extra', round(extra, 3), robot_contacts(api))
        if stall:
            dbg(' push stalled q', round(K.q(), 3))
            break
    return api.done or done_fn()



# ------------------------------------------- pinch-and-twist routine (copied from _sink_stove_common.py)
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


def geom_frame(api, gname):
    m, d = api.sim.model, api.sim.data
    gid = m.geom_name2id(gname)
    return np.array(d.geom_xpos[gid]), np.array(d.geom_xmat[gid]).reshape(3, 3), np.array(m.geom_size[gid])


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


def pinch_knob(api, turn_on: bool):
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



def stove_knob(api, turn_on: bool):
    K = Knob(api)
    q = K.q()
    if not K.top and STAGE:
        # staging pose just in front of / above the knob first: re-planning from there is short and collision-free
        c0, _ = K.ridge()
        api.move_to(c0 + K.out * STAGE_OUT + UP * STAGE_UP, None, grip=1.0, pos_tol=0.02, max_steps=60)
    for cycle in range(10):
        q = K.q()
        qw = wrap(q)
        if turn_on:
            s = float(np.sign(qw)) if abs(qw) > 0.05 else (1.0 if api.rng.random() < 0.5 else -1.0)
            done_fn = lambda: abs(wrap(K.q())) > 0.6
        else:
            s = -float(np.sign(qw))
            done_fn = lambda: abs(wrap(K.q())) < 0.15
        c, dl = K.ridge()
        # ridge end: front-panel knob -> the upper end; top knob -> the end nearer the robot
        if K.top:
            ref = api.base_pos() - c
        else:
            ref = UP
        end = 1.0 if np.dot(dl, ref) >= 0 else -1.0
        if cycle % 2 == 1:
            end = -end
        if K.top:
            approach = -UP
            finger = None
        else:
            tilt = np.radians(api.rng.uniform(35, 55))
            approach = unit(-np.cos(tilt) * K.out - np.sin(tilt) * UP)
            finger = None
        dbg('cycle', cycle, 'q', round(q, 3), 'top', K.top, 'out', np.round(K.out, 2), 'u', np.round(K.u, 2))
        ok = push_knob(api, K, s, end, done_fn, approach, finger, tip=float(api.rng.uniform(0.0, 0.005)) if cycle else 0.003,
                       plan=not K.top)
        # back off
        api.move_by(-unit(approach if K.top else K.out * -1) * 0.05, grip=1.0, max_steps=20)
        if api.done:
            return
