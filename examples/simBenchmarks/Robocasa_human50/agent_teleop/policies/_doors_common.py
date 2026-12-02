"""Shared helpers for hinged-door tasks (Open/Close Single/Double Door).

Geometry is read from privileged sim state (hinge joint anchor/axis/angle, handle and door-panel
geoms); the robot is moved only through RobotAPI.move_to / step / gripper.

Door frame (world, horizontal): for opening angle th (0 = closed, >0 = open)
  e(th): unit vector from the hinge towards the door's free edge
  n(th): outer normal of the door (the side the handle is on; faces the robot when closed)
Opening rotates the door about the hinge axis by +th in the "opening" sense.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

Z = np.array([0.0, 0.0, 1.0])


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-9)


def _hz(v):
    v = np.array(v, float)
    v[2] = 0.0
    return v


class Door:
    def __init__(self, api, joint_name: str):
        self.api, sim = api, api.sim
        m = sim.model
        self.jid = m.joint_name2id(joint_name)
        self.name = joint_name
        self.qadr = m.jnt_qposadr[self.jid]
        lo, hi = m.jnt_range[self.jid]
        self.sign = 1.0 if hi > abs(lo) else -1.0  # opening direction of qpos
        self.qmax = max(abs(lo), abs(hi))
        root = m.jnt_bodyid[self.jid]
        # all bodies in the door subtree
        bodies = {root}
        for b in range(m.nbody):
            p = b
            while p != 0 and p not in bodies:
                p = m.body_parentid[p]
            if p in bodies:
                bodies.add(b)
        self.geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies]
        hg = [g for g in self.geoms if "handle" in (m.geom_id2name(g) or "")
              and "visual" not in (m.geom_id2name(g) or "") and "connector" not in (m.geom_id2name(g) or "")]
        self.handle_gid = hg[0] if hg else None
        # robot faces the fixture: closed-door outer normal = -robot forward
        fwd = _unit(_hz(api.base_rot().apply([1.0, 0, 0])))
        self.n0 = -fwd
        # e0: horizontal, perpendicular to n0, pointing from hinge towards the handle (closed frame)
        cand = _unit(np.cross(Z, self.n0))
        rel = self.rot(-self.theta()).apply(self.handle() - self.anchor())
        self.e0 = cand if np.dot(cand, rel) > 0 else -cand
        # opening must move the free edge towards the robot: Rot(+th) e0 should gain +n0
        test = self.rot(0.3).apply(self.e0)
        if np.dot(test, self.n0) < 0:  # axis convention flipped -> fix sign of rotation helper
            self._axsign = -1.0
        self.r_handle = abs(np.dot(rel, self.e0))
        self.h_handle = np.dot(rel, self.n0)  # handle protrusion from hinge plane
        self.r_free, self.zlo, self.zhi, self.off_in, self.off_out = self._extent()

    _axsign = 1.0

    # --------------------------------------------------------------- state
    def q(self):
        return float(self.api.sim.data.qpos[self.qadr])

    def theta(self):
        return self.sign * self.q()

    def anchor(self):
        return np.array(self.api.sim.data.xanchor[self.jid])

    def axis(self):
        return _unit(self.api.sim.data.xaxis[self.jid])

    def rot(self, dth):
        """Rotation that opens the door by dth (rad) about the hinge axis."""
        return R.from_rotvec(self.axis() * self.sign * self._axsign * dth)

    def e(self, th=None):
        th = self.theta() if th is None else th
        return _unit(_hz(self.rot(th).apply(self.e0)))

    def n(self, th=None):
        th = self.theta() if th is None else th
        return _unit(_hz(self.rot(th).apply(self.n0)))

    def handle_axis(self):
        """(unit long axis, half length) of the handle geom, world frame."""
        m = self.api.sim.model
        g = self.handle_gid
        M = self.api.sim.data.geom_xmat[g].reshape(3, 3)
        if m.geom_type[g] == 6:  # box: longest side
            k = int(np.argmax(m.geom_size[g]))
            return M[:, k].copy(), float(m.geom_size[g][k])
        return M[:, 2].copy(), float(m.geom_size[g][1])

    def handle(self):
        return np.array(self.api.sim.data.geom_xpos[self.handle_gid])

    def point(self, r, off, z, th=None):
        """World point at radius r from hinge along the door, offset `off` along n (outer side +), height z."""
        th = self.theta() if th is None else th
        p = self.anchor() + r * self.e(th) + off * self.n(th)
        p[2] = z
        return p

    def _extent(self):
        """Free-edge radius and z-range of the door (box/AABB approximation of door geoms)."""
        sim, m = self.api.sim, self.api.sim.model
        a = self.anchor()
        e, n = self.e(), self.n()
        rmax, zlo, zhi, olo, ohi = 0.0, np.inf, -np.inf, 0.0, 0.0
        for g in self.geoms:
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue  # visual only
            c = sim.data.geom_xpos[g]
            M = sim.data.geom_xmat[g].reshape(3, 3)
            if m.geom_type[g] == 6:  # box
                half = np.abs(M) @ m.geom_size[g]
            else:
                half = np.full(3, m.geom_rbound[g])
            rmax = max(rmax, np.dot(c - a, e) + abs(np.dot(half, np.abs(e))))
            zlo, zhi = min(zlo, c[2] - half[2]), max(zhi, c[2] + half[2])
            if g != self.handle_gid and "handle" not in (m.geom_id2name(g) or ""):
                hn = abs(np.dot(half, np.abs(n)))
                olo, ohi = min(olo, np.dot(c - a, n) - hn), max(ohi, np.dot(c - a, n) + hn)
        return rmax, zlo, zhi, olo, ohi


def doors_of(api):
    f = api.env.door_fxtr
    m = api.sim.model
    names = [m.joint_id2name(j) for j in range(m.njnt)]
    js = [n for n in names if n and n.startswith(f.name + "_") and m.jnt_type[m.joint_name2id(n)] == 3]
    return [Door(api, j) for j in js]


# ------------------------------------------------------------------- orientations
def quat_from_axes(approach, finger):
    """eef quat (xyzw) with eef z = approach, eef y = finger axis (both world)."""
    z = _unit(approach)
    y = _unit(finger - np.dot(finger, z) * z)
    x = np.cross(y, z)
    return R.from_matrix(np.column_stack([x, y, z])).as_quat()


def log(api, *a):
    if getattr(api, "verbose", False):
        print(f"[t={api.t}]", *a, flush=True)


# ------------------------------------------------------------------- skills
def base_x(api, p):
    """Forward coordinate of a world point in the robot base frame."""
    return float(api.world_to_base(np.asarray(p) - api.base_pos())[0])


def finger_near(api, axis):
    """Return +-axis, whichever is closer to the current eef finger (y) axis (avoids needless 180 deg rolls)."""
    y = R.from_quat(api.eef_quat()).as_matrix()[:, 1]
    return axis if np.dot(axis, y) >= 0 else -axis


def grasp_handle(api, d, depth=0.005, dz=0.0, tilt=0.0):
    """Approach the (vertical bar) handle face-on and close the gripper on it (dz: height offset on the bar)."""
    n = d.n()
    ax, half = d.handle_axis()
    fing = np.cross(n, ax)
    q = quat_from_axes(_unit(-n - tilt * Z), finger_near(api, _unit(fing)))
    if abs(ax[2]) < 0.7:  # horizontal handle: offset along it instead of height
        dz = 0.0
    hp = d.handle() + [0, 0, dz]
    api.move_to(hp + 0.12 * n, q, grip=-1, max_steps=60, pos_tol=0.02, rot_tol=0.08)
    hp = d.handle() + [0, 0, dz]
    api.move_to(hp + 0.04 * n, q, grip=-1, max_steps=30, pos_tol=0.015)
    api.move_to(d.handle() + [0, 0, dz] - depth * n, q, grip=-1, max_steps=30, pos_tol=0.008, max_speed=0.5)
    api.gripper(True, 10)
    return q


def pull_arc(api, d, th_target, step=0.12, max_steps=120, min_bx=0.02, yaw_k=1.0, speed=0.6, release_at=None):
    """Rotate the grasped handle about the hinge until theta >= th_target (closed loop on the door angle)."""
    th0 = d.theta()
    g_closed = d.rot(-th0).apply(api.eef_pos() - d.anchor())
    q0 = R.from_quat(api.eef_quat())
    best, stall = th0, 0
    for _ in range(max_steps):
        th = d.theta()
        if th >= th_target:
            break
        tt = min(th + step, th_target + 0.05)
        p = d.anchor() + d.rot(tt).apply(g_closed)
        if base_x(api, p) < min_bx:
            break
        q = (d.rot(yaw_k * (tt - th0)) * q0).as_quat()
        g = -1 if (release_at is not None and th >= release_at) else 1
        api.move_to(p, q, grip=g, max_steps=1, pos_tol=0.0, rot_tol=0.0, max_speed=speed)
        if th > best + 0.01:
            best, stall = th, 0
        else:
            stall += 1
            if stall > 15:
                log(api, "pull stall: eef-handle", round(float(np.linalg.norm(api.eef_pos() - d.handle())), 3),
                    "target bx", round(base_x(api, p), 3), "eef bx", round(base_x(api, api.eef_pos()), 3), door_contacts(api, d))
                break
    log(api, "pull done th", round(np.degrees(d.theta()), 1))


def release_back(api, d, dist=0.08):
    api.gripper(False, 8)
    api.move_to(api.eef_pos() + dist * d.n(), grip=-1, max_steps=25, pos_tol=0.02)


def push_arc(api, d, r, z, side, th_goal, approach_sign=-1.0, step=0.25, max_steps=200, off=0.035,
             stop=None):
    """Sweep the door with the closed hand at radius r: side=-1 pushes the inner face (opens),
    side=+1 pushes the outer face (closes). Hand approach axis = approach_sign * e."""
    direction = 1.0 if side < 0 else -1.0
    stall, best = 0, d.theta()
    for _ in range(max_steps):
        th = d.theta()
        if (direction > 0 and th >= th_goal) or (direction < 0 and th <= th_goal):
            break
        if stop is not None and stop():
            break
        tt = th + direction * step
        rr = r(tt) if callable(r) else r
        p = d.point(rr, side * off, z, tt)
        if approach_sign == 0.0:  # hand pointing up, fingers across the door
            q = quat_from_axes(Z, finger_near(api, d.n(tt)))
        else:
            q = quat_from_axes(approach_sign * d.e(tt), finger_near(api, Z))
        api.move_to(p, q, grip=1, max_steps=1, pos_tol=0.0, rot_tol=0.0, max_speed=0.7)
        if direction * (th - best) > 0.005:
            best, stall = th, 0
        else:
            stall += 1
            if stall > 25:
                break
    log(api, "push done th", round(np.degrees(d.theta()), 1))


def door_coords(d, p):
    v = np.asarray(p) - d.anchor()
    return round(float(np.dot(v, d.e())), 3), round(float(np.dot(v, d.n())), 3)


def contacts(api):
    """Debug: robot-vs-world contact pairs (names)."""
    sim, m = api.sim, api.sim.model
    out = set()
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        a, b = m.geom_id2name(c.geom1) or str(c.geom1), m.geom_id2name(c.geom2) or str(c.geom2)
        ra, rb = a.startswith(("robot", "gripper", "mobilebase")), b.startswith(("robot", "gripper", "mobilebase"))
        if ra != rb:
            out.add((a, b) if ra else (b, a))
    return sorted(out)


def front_point(d, s, dx, z):
    """World point at lateral coordinate s (along the closed door, from the hinge) and distance dx in
    front of the closed door plane (towards the robot), height z."""
    p = d.anchor() + s * d.e0 + dx * d.n0
    p[2] = z
    return p


def wiper_quat(api, d):
    """Hand pointing straight into the fixture (along -n0), fingers vertical (thin profile sideways)."""
    return quat_from_axes(-d.n0, finger_near(api, Z))


def sweep(api, d, s_from, s_to, dx_from, dx_to, z, done, ds=0.04, max_steps=150, grip=1, tol=0.04, speed=0.8):
    """Track the (closed) hand along the front line s_from -> s_to (dx interpolated): the target
    advances along the path whenever the hand has caught up with it (so it slows down while pushing).
    Stops when done() or at the end of the path. Returns done()."""
    q = wiper_quat(api, d)
    L = float(np.hypot(s_to - s_from, dx_to - dx_from)) + 1e-6
    path = lambda u: front_point(d, s_from + u * (s_to - s_from), dx_from + u * (dx_to - dx_from), z)
    u, stall = 0.0, 0
    for _ in range(max_steps):
        if done():
            return True
        un = min(1.0, u + ds / L)
        api.move_to(path(un), q, grip=grip, max_steps=1, pos_tol=0, rot_tol=0, max_speed=speed)
        if np.linalg.norm(api.eef_pos() - path(u)) < tol or np.linalg.norm(api.eef_pos() - path(un)) < tol:
            if u >= 1.0:
                break
            u, stall = un, 0
        else:
            stall += 1
            if stall > 15:
                log(api, "sweep stalled at u", round(u, 2))
                break
    return done()

def open_by_pull(api, d, th_goal=np.radians(95), yaw_k=1.3, dz_frac=-0.6):
    th_goal = min(th_goal, d.qmax - 0.02)
    yaw_k = getattr(api, "yaw_k", None) or yaw_k
    dz_frac = getattr(api, "dz", None) if getattr(api, "dz", None) is not None else dz_frac
    _, half = d.handle_axis()
    log(api, d.name, "r_handle", round(d.r_handle, 3), "r_free", round(d.r_free, 3), "qmax", d.qmax, "half", round(half, 3))
    grasp_handle(api, d, dz=dz_frac * half, tilt=getattr(api, "tilt", 0.0), depth=getattr(api, "depth", 0.005))
    pull_arc(api, d, th_goal, min_bx=-0.5, max_steps=200, yaw_k=yaw_k)
    release_back(api, d, 0.06)


def push_open_under(api, d, th_goal, r_p=0.2):
    """Fallback when the pull stalls (arm blocked): pass the hand under the door's bottom edge to its
    inner side and push the inner face near the hinge until open."""
    log(api, "fallback under-push from th", round(np.degrees(d.theta()), 1))
    z_under = d.zlo - 0.07
    r0, off0 = door_coords(d, api.eef_pos())
    oi = d.off_in - 0.06
    qa = quat_from_axes(-d.e(), finger_near(api, Z))
    zp = d.zlo + 0.08
    for name, p, q in (("down", d.point(r0, max(off0, 0.08), z_under), None),
                       ("in", d.point(r_p + 0.05, max(off0, 0.08), z_under), None),
                       ("cross", d.point(r_p + 0.05, oi - 0.03, z_under), None),
                       ("rot", d.point(r_p, oi, z_under), qa),
                       ("up", d.point(r_p, oi, zp), qa)):
        ok = api.move_to(p, q, grip=-1 if q is None else 1, max_steps=40, pos_tol=0.02, rot_tol=0.1)
        log(api, "under", name, ok, door_coords(d, api.eef_pos()), contacts(api))
    push_arc(api, d, r_p, zp, side=-1, th_goal=th_goal, stop=lambda: api.done)
    api.move_to(api.eef_pos() - 0.05 * d.n(), grip=1, max_steps=10, pos_tol=0.03)


def door_on_counter(api, d):
    """True for appliances standing on the counter (microwave): no free space under the door."""
    return type(api.env.door_fxtr).__name__ == "Microwave" or d.zlo - api.base_pos()[2] < 0.45


def close_tip(api, d, z, th_goal, r_frac=0.75, max_steps=120):
    """Finish closing a nearly closed door: fingertips pressed on its outer face, following the arc shut."""
    if d.theta() <= th_goal:
        return
    # press beside the handle (not on it: the fingers could hook the bar when retreating)
    r = d.r_handle - 0.10
    qn = lambda th: quat_from_axes(-d.n(th), finger_near(api, Z))
    api.move_to(d.point(r, abs(d.off_out) + 0.06, z), qn(d.theta()), grip=1, max_steps=25, pos_tol=0.03, rot_tol=0.15)
    for _ in range(max_steps):
        th = d.theta()
        if th <= th_goal:
            break
        tt = th - 0.3
        api.move_to(d.point(r, abs(d.off_out) - 0.02, z, tt), qn(tt), grip=1, max_steps=1, pos_tol=0, rot_tol=0, max_speed=1.0)
    log(api, "close tip th", round(np.degrees(d.theta()), 1), contacts(api)[:2], "door:", door_contacts(api, d))


def close_by_sweep(api, d, D=0.10, dx_cross=0.06, th_goal=0.035, z_under=0.10, D2=0.22):
    """Close an open door: pass the hand under the door's bottom edge close to the hinge (the open door
    overhangs free space there) to its outer side, raise it next to the hinge, then sweep it across
    the fixture front while lowering it towards the front plane: the side of the hand (pointing
    into the fixture) pushes the door's outer face shut."""
    bz = api.base_pos()[2]
    z_push = float(np.clip(d.handle()[2], d.zlo + 0.08, d.zhi - 0.08))
    zc = d.zlo - (getattr(api, 'zu', None) or z_under)
    log(api, d.name, "th", round(np.degrees(d.theta()), 1), "r_free", round(d.r_free, 3), "z", round(d.zlo - bz, 2), round(d.zhi - bz, 2),
        "off_out", round(d.off_out, 3), "anchor bx", round(base_x(api, d.anchor()), 3))
    q_flat = quat_from_axes(-d.n0, finger_near(api, d.e0))  # thin vertically while passing under the door
    q_w = quat_from_axes(-d.n0, finger_near(api, Z))
    PW = 0.10  # half width of the hand along the finger axis
    s_out = -abs(d.off_out) - 0.05
    s_rise = -abs(d.off_out) - (getattr(api, "srise", None) or 0.06)
    for name, p, q in (("pa", front_point(d, PW + 0.12, 0.20, zc + 0.08), q_flat),
                       ("p0", front_point(d, PW + 0.08, dx_cross, zc), q_flat),
                       ("p1", front_point(d, -abs(d.off_out) - PW - 0.05, dx_cross, zc), q_flat),
                       ("p2", front_point(d, s_rise, D, zc), q_w),
                       ("p3", front_point(d, s_rise, D, z_push), q_w),
                       ("p4", front_point(d, s_rise, D2, z_push), q_w)):
        ok = api.move_to(p, q, grip=1, max_steps=25 if name in ("p2", "p3", "p4") else 40,
                         pos_tol=0.05 if name in ("p2", "p3", "p4") else 0.025, rot_tol=0.15)
        log(api, name, ok, "err", round(float(np.linalg.norm(api.eef_pos() - p)), 3), "th", round(np.degrees(d.theta()), 1), contacts(api))
    s_end = d.r_free - 0.04
    D2 = getattr(api, "d2", None) or D2
    ok = sweep(api, d, s_rise, s_end, D2, -0.01, z_push, done=lambda: d.theta() <= np.radians(getattr(api, "swth", None) or 30), max_steps=250)
    log(api, "sweep", ok, "th", round(np.degrees(d.theta()), 1), contacts(api))
    close_tip(api, d, z_push, th_goal)
    api.move_to(api.eef_pos() + 0.08 * d.n0, grip=1, max_steps=10, pos_tol=0.03)

def door_contacts(api, d):
    """Debug: contacts of the door subtree with anything except the gripper."""
    sim, m = api.sim, api.sim.model
    gs = set(d.geoms)
    out = set()
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        if (c.geom1 in gs) != (c.geom2 in gs):
            o = c.geom2 if c.geom1 in gs else c.geom1
            n = m.geom_id2name(o) or str(o)
            if not n.startswith("gripper"):
                out.add(n)
    return sorted(out)


def open_by_wiper(api, d, th_pull=np.radians(25), th_goal=np.radians(95), dx=0.08):
    """Crack the door open with the handle, then reach around its free edge to the inner side and
    sweep the hand (pointing into the fixture) sideways towards the hinge: the hand pushes the door's
    inner face open. Suits doors whose inner side faces the robot when open (double doors)."""
    log(api, d.name, "r_handle", round(d.r_handle, 3), "r_free", round(d.r_free, 3))
    grasp_handle(api, d)
    pull_arc(api, d, th_pull, min_bx=-0.5)
    api.gripper(False, 6)
    api.move_to(api.eef_pos() + 0.07 * d.n(), grip=-1, max_steps=20, pos_tol=0.015)
    z = d.handle()[2]
    th = d.theta()
    api.move_to(d.point(d.r_free + 0.06, 0.06, z), grip=-1, max_steps=40, pos_tol=0.02)
    s0 = d.r_free * np.cos(th) + 0.06
    ok = api.move_to(front_point(d, s0, dx, z), wiper_quat(api, d), grip=1, max_steps=50, pos_tol=0.02, rot_tol=0.1)
    log(api, "wiper start", ok, "th", round(np.degrees(d.theta()), 1), contacts(api))
    sweep(api, d, s0, 0.02, dx, dx, z, done=lambda: d.theta() >= th_goal, max_steps=200)
    log(api, "wiper done th", round(np.degrees(d.theta()), 1), contacts(api))
    api.move_to(api.eef_pos() + 0.06 * d.n0, grip=1, max_steps=10, pos_tol=0.03)


def open_by_tip(api, d, th_pull=np.radians(40), th_goal=np.radians(95), r_end=0.3, fwd=0.0, use_rot=True, edge_margin=0.07):
    """Crack the door open with the handle, reach around its free edge and push its inner face with the
    fingertips (hand pointing at the face), following the door's arc towards r_end."""
    log(api, d.name, "r_handle", round(d.r_handle, 3), "r_free", round(d.r_free, 3), "off_in", round(d.off_in, 3))
    grasp_handle(api, d)
    pull_arc(api, d, th_pull, min_bx=-0.5)
    api.gripper(False, 6)
    api.move_to(api.eef_pos() + 0.07 * d.n(), grip=-1, max_steps=20, pos_tol=0.015)
    z = d.handle()[2]
    rf = d.r_free + edge_margin
    qt = lambda th: quat_from_axes(_unit(d.n(th) - fwd * d.n0), finger_near(api, d.e(th)))
    wps = (("out", rf, 0.07, None), ("rot", rf + 0.08, 0.15, qt(d.theta())),
                            ("in", rf, d.off_in - 0.10, qt(d.theta())),
                            ("face", d.r_free - 0.06, d.off_in - 0.04, qt(d.theta())))
    for name, r, off, q in wps:
        if name == "rot" and not use_rot:
            continue
        ok = api.move_to(d.point(r, off, z), q, grip=1 if q is not None else -1, max_steps=40, pos_tol=0.02, rot_tol=0.1)
        log(api, name, ok, "th", round(np.degrees(d.theta()), 1), door_coords(d, api.eef_pos()), contacts(api))
    th_s = d.theta()
    stall, best = 0, th_s
    for _ in range(220):
        th = d.theta()
        if th >= th_goal:
            break
        tt = th + 0.2
        a = np.clip((tt - th_s) / max(th_goal - th_s, 1e-3), 0, 1)
        r = (d.r_free - 0.06) * (1 - a) + r_end * a
        tgt = d.point(r, d.off_in + 0.01, z, tt)
        api.move_to(tgt, qt(tt), grip=1, max_steps=1, pos_tol=0, rot_tol=0, max_speed=0.7)
        if api.t % 20 == 0:
            log(api, "tip th", round(np.degrees(th), 1), "r", round(r, 2), "tgt b", np.round(api.world_to_base(tgt - api.base_pos()), 2),
                "eef b", np.round(api.world_to_base(api.eef_pos() - api.base_pos()), 2), contacts(api)[:2])
        if th > best + 0.005:
            best, stall = th, 0
        else:
            stall += 1
            if stall > 25:
                break
    log(api, "tip push done th", round(np.degrees(d.theta()), 1), contacts(api))
    api.move_to(api.eef_pos() - 0.06 * d.n(), grip=1, max_steps=10, pos_tol=0.03)


def hinge_on_left(api, d):
    """True if the door's hinge is on the robot's left (+y in the base frame) of its handle."""
    return float(api.world_to_base(d.e0)[1]) < 0  # closed door extends from the hinge to the robot's right


def close_by_up(api, d, r_push=0.25, th_goal=0.035, dx_cross=0.06):
    """Close an open wall-cabinet door from below: pass the hand under the door's bottom edge to its outer
    side with the hand pointing up (forearm stays under the door), raise the fingers above the door's
    bottom edge and push its outer face shut along the door's arc."""
    zc = d.zlo - (getattr(api, 'zu', None) or 0.25)
    z_push = d.zlo + 0.07
    q_flat = quat_from_axes(-d.n0, finger_near(api, d.e0))
    q_up = lambda th: quat_from_axes(Z, finger_near(api, d.n(th)))
    PW = 0.10
    log(api, d.name, "th", round(np.degrees(d.theta()), 1), "zlo", round(d.zlo - api.base_pos()[2], 2))
    for name, p, q in (("pa", front_point(d, PW + 0.12, 0.20, zc + 0.08), q_flat),
                       ("p0", front_point(d, PW + 0.08, dx_cross, zc), q_flat),
                       ("p1", front_point(d, -abs(d.off_out) - PW - 0.05, dx_cross, zc), q_flat),
                       ("p2", d.point(r_push, abs(d.off_out) + 0.06, zc - 0.05), q_up(d.theta())),
                       ("p3", d.point(r_push, abs(d.off_out) + 0.04, z_push), q_up(d.theta()))):
        ok = api.move_to(p, q, grip=1, max_steps=40, pos_tol=0.025, rot_tol=0.12)
        log(api, name, ok, "err", round(float(np.linalg.norm(api.eef_pos() - p)), 3), "th", round(np.degrees(d.theta()), 1), contacts(api)[:2],
            {k: round(v, 2) for k, v in api.env.door_fxtr.get_door_state(api.env).items()})
    push_arc(api, d, r_push, z_push, side=+1, th_goal=th_goal, approach_sign=0.0, stop=lambda: d.theta() <= np.radians(getattr(api, "upth", None) or 45))
    log(api, "up push th", round(np.degrees(d.theta()), 1), contacts(api))
    if d.theta() > th_goal:
        api.move_to(api.eef_pos() + [0, 0, -0.06] + 0.06 * d.n(), grip=1, max_steps=12, pos_tol=0.03)
        close_tip(api, d, z_push + 0.06, th_goal)


def beside_hinge_blocked(api, d, s_range=(-0.08, -0.01), dx_range=(0.05, 0.35), dz_below=0.3):
    """True if a fridge stands right beside the door's hinge in front of the cabinet
    plane, where close_by_sweep / close_by_up pass the hand under the door and rise next to the hinge.
    Uses collision-geom AABBs (privileged state); s: lateral coordinate along e0 from the hinge
    (negative = beyond the hinge), dx: distance in front of the closed door plane."""
    if type(api.env.door_fxtr).__name__ == "Microwave":
        return False  # microwave doors: the standard paths work (the thick door and front block close_outer_edge)
    sim, m = api.sim, api.sim.model
    own = api.env.door_fxtr.name
    a = d.anchor()
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        name = m.geom_id2name(g) or ""
        if "fridge" not in name or name.startswith(own):
            continue
        c = sim.data.geom_xpos[g]
        M = sim.data.geom_xmat[g].reshape(3, 3)
        half = np.abs(M) @ m.geom_size[g] if m.geom_type[g] == 6 else np.full(3, m.geom_rbound[g])
        lo, hi = c - half, c + half
        if hi[2] < d.zlo - dz_below or lo[2] > d.zhi:
            continue
        # AABB extent along e0 / n0 (both horizontal, axis-aligned with the kitchen walls)
        sc, dc = np.dot(c - a, d.e0), np.dot(c - a, d.n0)
        sh, dh = np.dot(half, np.abs(d.e0)), np.dot(half, np.abs(d.n0))
        if sc + sh > s_range[0] and sc - sh < s_range[1] and dc + dh > dx_range[0] and dc - dh < dx_range[1]:
            log(api, "beside hinge:", name)
            return True
    return False


def close_outer_edge(api, d, th_goal=0.035, r_margin=0.07):
    """Close an open wall-cabinet door whose hinge side is blocked (fridge beside the hinge): pass the
    hand under the door's bottom edge near its free edge (the door overhangs free space there) to its
    outer side, then press the fingertips (hand pointing at the outer face, fingers vertical) on the
    outer face just above its bottom edge and follow the door's arc shut."""
    r = d.r_free - r_margin + api.rng.uniform(-0.03, 0.03)
    zc = d.zlo - 0.10
    zp = d.zlo + 0.06
    on = abs(d.off_out)
    qn = lambda th: quat_from_axes(-d.n(th), finger_near(api, Z))
    q0 = qn(d.theta())
    log(api, d.name, "outer-edge close th", round(np.degrees(d.theta()), 1))
    for name, p, q in (("in", d.point(r, -0.10, zc), None),
                       ("cross", d.point(r, on + 0.10, zc), q0),
                       ("up", d.point(r, on + 0.08, zp), q0)):
        ok = api.move_to(p, q, grip=1, max_steps=50, pos_tol=0.025, rot_tol=0.15)
        log(api, name, ok, "err", round(float(np.linalg.norm(api.eef_pos() - p)), 3), "th", round(np.degrees(d.theta()), 1),
            door_coords(d, api.eef_pos()), contacts(api)[:3])
    stall, best = 0, d.theta()
    for _ in range(250):
        th = d.theta()
        if th <= th_goal or api.done:
            break
        tt = th - 0.25
        dep = 0.03 if th > 0.2 else 0.06  # press deeper for the last degrees (door seal)
        api.move_to(d.point(r, on - dep, zp, tt), qn(tt), grip=1, max_steps=1, pos_tol=0, rot_tol=0, max_speed=0.8)
        if th < best - 0.005:
            best, stall = th, 0
        else:
            stall += 1
            if stall > 30:
                break
    log(api, "outer-edge push done th", round(np.degrees(d.theta()), 1))
    api.move_to(api.eef_pos() + 0.06 * d.n(), grip=1, max_steps=10, pos_tol=0.03)
