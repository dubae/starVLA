"""Shared helpers for the coffee-machine task policies (read-only state + api motions)."""
import numpy as np
from scipy.spatial.transform import Rotation as R


def tool_axis(q):
    """Gripper approach axis (eef local z) in world frame."""
    return R.from_quat(q).apply([0.0, 0.0, 1.0])


def point_tool(q, d):
    """Quaternion (xyzw) obtained by minimally rotating q so its tool axis points along d."""
    a, d = tool_axis(q), np.asarray(d, float) / np.linalg.norm(d)
    ax = np.cross(a, d)
    s, c = np.linalg.norm(ax), float(np.dot(a, d))
    if s < 1e-8:
        return np.asarray(q)
    rot = R.from_rotvec(ax / s * np.arctan2(s, c))
    return (rot * R.from_quat(q)).as_quat()


def fwd(api):
    """Robot base forward direction (horizontal, world frame)."""
    f = api.base_rot().apply([1.0, 0.0, 0.0])
    f[2] = 0
    return f / np.linalg.norm(f)


def obj_pos(api, name="obj"):
    return np.array(api.sim.data.body_xpos[api.env.obj_body_id[name]])


def obj_quat(api, name="obj"):
    """Object orientation, xyzw."""
    w, x, y, z = api.sim.data.body_xquat[api.env.obj_body_id[name]]
    return np.array([x, y, z, w])


def obj_vertices(api, prefix="obj_"):
    """World-frame vertices of the object's collision meshes (read-only geometry query)."""
    m, d = api.sim.model, api.sim.data
    pts = []
    for g in range(m.ngeom):
        nm = m.geom_id2name(g) or ""
        if not nm.startswith(prefix) or nm.endswith("_vis") or m.geom_type[g] != 7:
            continue
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        v = np.asarray(m.mesh_vert[a:a + n], float)
        pts.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
    return np.concatenate(pts)


def mug_geometry(api):
    """Mug geometry from its collision meshes: rim center c (xy), rim radius r, z top/bottom, handle
    direction h (unit xy, world), handle outer-bar point hp (world xyz) and handle z range hz."""
    V = obj_vertices(api)
    zt, zb = V[:, 2].max(), V[:, 2].min()
    rim = V[V[:, 2] > zt - 0.01]
    c = 0.5 * (rim[:, :2].min(0) + rim[:, :2].max(0))
    r = np.median(np.linalg.norm(rim[:, :2] - c, axis=1))
    rel = V[:, :2] - c
    rad = np.linalg.norm(rel, axis=1)
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    ab = ((ang + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    zbin = ((V[:, 2] - zb) / 0.01).astype(int)
    excess = np.zeros(36)
    body_r = {}
    for k in np.unique(zbin):
        s = zbin == k
        mx = np.full(36, np.nan)
        for a in np.unique(ab[s]):
            mx[a] = rad[s & (ab == a)].max()
        br = np.nanmedian(mx)
        body_r[k] = br
        excess += np.nan_to_num(np.clip(mx - br - 0.008, 0, None))
    out = dict(c=c, r=r, zt=zt, zb=zb, h=None, hp=None, hz=None)
    if excess.max() <= 0:
        return out
    a0 = (np.argmax(excess) + 0.5) / 36 * 2 * np.pi - np.pi
    h0 = np.array([np.cos(a0), np.sin(a0)])
    br_v = np.array([body_r[k] for k in zbin])
    hs = (rad > br_v + 0.008) & (rel @ h0 > 0.8 * rad)
    if hs.sum() < 3:
        return out
    h = rel[hs].mean(0)
    h /= np.linalg.norm(h)
    H = V[hs]
    hr = (H[:, :2] - c) @ h
    outer = H[hr > hr.max() - 0.012]
    hp = np.r_[c + (hr.max() - 0.007) * h, 0.5 * (outer[:, 2].min() + outer[:, 2].max())]
    out.update(h=h, hp=hp, hz=(H[:, 2].min(), H[:, 2].max()), hext=hr.max())
    return out


def grasp_quat(q_now, u, d):
    """Gripper orientation with tool axis d and finger (closing) axis +-u; picks the sign closer to q_now."""
    z = np.asarray(d, float) / np.linalg.norm(d)
    y = np.asarray(u, float) - np.dot(u, z) * z
    y /= np.linalg.norm(y)
    best = None
    for s in (1, -1):
        M = np.column_stack([np.cross(s * y, z), s * y, z])
        q = R.from_matrix(M).as_quat()
        ang = (R.from_quat(q) * R.from_quat(q_now).inv()).magnitude()
        if best is None or ang < best[0]:
            best = (ang, q)
    return best[1]


def track(api, target_fn, quat, steps, tol=0.006, max_speed=1.0, grip=None, gain=1.0):
    """Servo the eef with a target recomputed every step (closed loop on object state)."""
    for _ in range(steps):
        tgt = target_fn()
        if np.linalg.norm(tgt - api.eef_pos()) < tol:
            return True
        api.move_to(pos=tgt, quat=quat, grip=grip, max_steps=1, pos_tol=0.0, max_speed=max_speed, gain=gain)
    return False


def contacts(api, a, b):
    """List of (geom1, geom2) contact name pairs where one name contains a and the other b."""
    m, d = api.sim.model, api.sim.data
    out = []
    for c in d.contact[:d.ncon]:
        n1, n2 = m.geom_id2name(c.geom1) or "", m.geom_id2name(c.geom2) or ""
        if (a in n1 and b in n2) or (a in n2 and b in n1):
            out.append((n1, n2))
    return out


_COL = np.array([1, 0, 0, 0, 0, 0], np.uint8)  # collision geoms only (group 0)


def ray(api, start, direction, exclude_body=-1):
    """Raycast against collision geoms, ignoring the robot. Returns (distance or None, geom name)."""
    import mujoco
    gid = np.zeros(1, np.int32)
    start, direction = np.asarray(start, float), np.asarray(direction, float)
    travelled = 0.0
    for _ in range(6):
        dist = mujoco.mj_ray(api.sim.model._model, api.sim.data._data, start + travelled * direction,
                             direction, _COL, 1, exclude_body, gid)
        if dist < 0:
            return None, ""
        name = api.sim.model.geom_id2name(int(gid[0])) or ""
        if not (name.startswith("robot0") or name.startswith("gripper0") or name.startswith("mobilebase")):
            return travelled + dist, name
        travelled += dist + 0.002
    return None, ""


def clear_above(api, pts, height, exclude_body=-1):
    """True if nothing is hit by vertical rays of length `height` from every point in pts."""
    for p in pts:
        d, _ = ray(api, p, [0, 0, 1.0], exclude_body)
        if d is not None and d < height:
            return False
    return True


def landing_spot(api, c_xy, radius, counter_name, dirs, s_range, exclude_body=-1, z_from=None):
    """First point c + s*dir (s increasing, dirs in order) whose disc of `radius` lies on the counter
    fixture with nothing overhead. Returns (xy, surface z) or (None, None)."""
    zs = z_from
    ring = [np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    for s in s_range:
        for dvec in dirs:
            p = np.asarray(c_xy) + s * np.asarray(dvec)[:2]
            ok, zz = True, []
            for o in [np.zeros(2)] + [radius * v for v in ring]:
                d, nm = ray(api, np.r_[p + o, zs], [0, 0, -1.0], exclude_body)
                if d is None or not nm.startswith(counter_name):
                    ok = False
                    break
                zz.append(zs - d)
            if not ok or np.ptp(zz) > 0.01:
                continue
            if not clear_above(api, [np.r_[p, zz[0] + 0.01]], 0.25, exclude_body):
                continue
            return p, float(np.mean(zz))
    return None, None
