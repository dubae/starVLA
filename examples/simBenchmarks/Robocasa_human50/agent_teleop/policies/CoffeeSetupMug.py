"""CoffeeSetupMug, two phases.
1) Rim grasp (fingers straddle the mug wall, gripper pointing down), lift the mug just above the
   drip tray, turn it so its handle points back towards the robot (as a served mug sits), and set it
   down on the tray at the free spot closest to the dispenser where the mug and the hand above it
   clear the machine (raycast search). Release.
2) Pinch the handle's outer bar (gripper tilted / horizontal so the hand stays below overhangs, as
   in CoffeeServeMug) and slide the mug along the tray under the dispenser, closed loop on the mug
   position. Release, withdraw along the handle direction, retract."""
import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

_spec = importlib.util.spec_from_file_location("_coffee_common", Path(__file__).with_name("_coffee_common.py"))
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)

DEPTH = 0.02           # rim grasp depth below the rim
HANDLE_BACK = 145.0    # final handle direction, degrees from the robot's forward axis
TILT = np.radians(30)  # handle pinch: tool tilt outwards


def dbg(api, *a):
    if getattr(api, "dbg", 0):
        print(api.t, *a)


def rot2(v, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def strip_clear(api, grip_xy, axis, z0, bid, up=0.14):
    """Is the volume of a top-down hand (long axis `axis`) above grip point free up to z0+up?"""
    across = np.array([-axis[1], axis[0]])
    pts = [np.r_[grip_xy + s * axis + w * across, z0] for s in (-0.1, -0.05, 0.0, 0.05, 0.1) for w in (-0.035, 0.0, 0.035)]
    return C.clear_above(api, pts, up, bid)


def on_tray(api, p, rad, tray_top, cm_name, bid):
    for o in [np.zeros(2)] + [rad * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]:
        d, nm = C.ray(api, np.r_[p + o, tray_top + 0.02], [0, 0, -1.0], bid)
        if d is None or not nm.startswith(cm_name) or abs(d - 0.02) > 0.006:
            return False
    return True


def run(api):
    env = api.env
    cm = env.coffee_machine
    f = C.fwd(api)[:2]
    left = np.array([-f[1], f[0]])
    g = C.mug_geometry(api)
    bid = env.obj_body_id["obj"]
    recep = api.site_pos(cm.naming_prefix + "receptacle_place_site")
    tray_top = recep[2]
    H = g["zt"] - g["zb"]
    c0, r = g["c"], g["r"]
    ang = lambda v: np.arctan2(v @ left, v @ f)
    hs = 1.0 if g["h"] is None or ang(g["h"]) > 0 else -1.0
    h_now = g["h"] if g["h"] is None else g["h"]
    dpsi = 0.0 if g["h"] is None else (np.radians(hs * HANDLE_BACK) - ang(g["h"]) + np.pi) % (2 * np.pi) - np.pi
    # ---------------- phase 1 plan: rim grasp direction and staging spot
    cands = sorted([recep[:2] + a * f + b * left for a in np.arange(0.0, -0.14, -0.01) for b in np.arange(-0.09, 0.091, 0.01)],
                   key=lambda p: np.linalg.norm(p - recep[:2]))
    best = None
    for a1 in (-hs * 120, -hs * 150, 180, -hs * 90):
        u1 = rot2(f, np.radians(a1))      # finger axis after turning
        u0 = rot2(u1, -dpsi)              # finger axis now
        if not strip_clear(api, c0 + r * u0, u0, g["zt"] + 0.01, bid):
            continue
        for p in cands:
            if best is not None and np.linalg.norm(p - recep[:2]) >= best[0] - 1e-6:
                break
            if not on_tray(api, p, 0.045, tray_top, cm.name, bid):
                continue
            ring = [np.r_[p + 0.045 * np.array([np.cos(t), np.sin(t)]), tray_top + 0.005] for t in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
            if not C.clear_above(api, ring + [np.r_[p, tray_top + 0.005]], H + 0.03, bid):
                continue
            if strip_clear(api, p + r * u1, u1, tray_top + H + 0.01, bid):
                best = (np.linalg.norm(p - recep[:2]), p, u0, u1)
                break
    if best is None:
        u1 = rot2(f, np.radians(-hs * 120))
        best = (None, recep[:2] - 0.06 * f, rot2(u1, -dpsi), u1)
    _, spot, u0, u1 = best
    dbg(api, "dpsi", int(np.degrees(dpsi)), "spot rel recep (f,l)", np.round([(spot - recep[:2]) @ f, (spot - recep[:2]) @ left], 3), "u1", int(np.degrees(ang(u1))))
    # ---------------- phase 1 execute
    q0 = C.grasp_quat(api.eef_quat(), np.r_[u0, 0], [0, 0, -1.0])
    gp = np.r_[c0 + r * u0 + api.rng.uniform(-0.002, 0.002, 2), g["zt"] - DEPTH]
    api.move_to(pos=gp + np.array([0, 0, 0.08]), quat=q0, grip=-1, max_steps=100, pos_tol=0.015, rot_tol=0.08)
    api.move_to(pos=gp + np.array([0, 0, 0.02]), quat=q0, grip=-1, max_steps=40, pos_tol=0.008)
    api.move_to(pos=gp, quat=q0, grip=-1, max_steps=40, pos_tol=0.005, max_speed=0.5)
    dbg(api, "rim grasp err", (api.eef_pos() - gp).round(3))
    api.gripper(True, 15)
    m0 = C.obj_pos(api)
    zb_rel = g["zb"] - m0[2]
    carry_z = tray_top + 0.012 - zb_rel
    q1 = (R.from_rotvec([0, 0, dpsi]) * R.from_quat(q0)).as_quat()
    off = lambda: api.eef_pos() - C.obj_pos(api)
    api.move_to(pos=api.eef_pos() + np.array([0, 0, max(0.0, carry_z - m0[2]) + 0.015]), quat=q0, grip=1, max_steps=60, max_speed=0.6, pos_tol=0.01)
    tilt = lambda: round(float(np.degrees(np.arccos(np.clip(R.from_quat(C.obj_quat(api)).apply([0, 0, 1.0])[2], -1, 1)))), 1)
    dbg(api, "lifted tilt", tilt(), "dz", round(C.obj_pos(api)[2] - m0[2], 3))
    api.move_to(pos=api.eef_pos(), quat=q1, grip=1, max_steps=60, pos_tol=0.01, rot_tol=0.06)
    dbg(api, "turned tilt", tilt(), "yaw err", round(float(np.degrees((R.from_quat(q1) * R.from_quat(api.eef_quat()).inv()).magnitude())), 1))
    for _ in range(3):
        api.move_to(pos=np.r_[spot, carry_z] + off(), quat=q1, grip=1, max_steps=60, max_speed=0.6, pos_tol=0.006)
    dbg(api, "over spot", np.round(C.obj_pos(api)[:2] - spot, 3), "tilt", tilt(), C.contacts(api, "robot0", "")[:2], C.contacts(api, "obj", "")[:2])
    for _ in range(12):
        if C.contacts(api, "obj", cm.name) or C.contacts(api, "obj", "counter"):
            break
        api.move_to(pos=api.eef_pos() + np.array([0, 0, -0.005]), quat=q1, grip=1, max_steps=1, pos_tol=0.0, max_speed=0.3)
    api.gripper(False, 10)
    api.move_to(pos=api.eef_pos() + np.array([0, 0, 0.05]), quat=q1, grip=-1, max_steps=30, pos_tol=0.01)
    dbg(api, "staged rel recep", np.round(C.obj_pos(api) - recep, 3))
    if api.done:
        return api.finish()
    # ---------------- phase 2: handle pinch and slide under the dispenser
    g = C.mug_geometry(api)
    if g["h"] is None:
        return
    h = np.r_[g["h"], 0.0]
    t = np.cross([0, 0, 1.0], h)
    gp = g["hp"].copy()
    gp[2] = max(gp[2], g["hz"][1] - 0.012)
    shift = np.r_[recep[:2] - g["c"], 0.0]
    def hand_free(pt):
        strip = [pt + s * t + (0.035 + rr) * h + np.array([0, 0, 0.03]) for s in (-0.09, -0.045, 0, 0.045, 0.09) for rr in (-0.025, 0.025)]
        return C.clear_above(api, strip, 0.12, bid)
    topdown = hand_free(gp) and hand_free(gp + shift)
    if topdown:
        q = C.grasp_quat(api.eef_quat(), t, -np.cos(TILT) * np.array([0, 0, 1.0]) - np.sin(TILT) * h)
    else:
        gp[2] = 0.5 * (g["hz"][0] + g["hz"][1])
        q = C.grasp_quat(api.eef_quat(), t, -h)
    dbg(api, "phase2 handle ang", int(np.degrees(ang(g["h"]))), "topdown", topdown)
    far = gp + 0.14 * h
    api.move_to(pos=far + np.array([0, 0, 0.06]), quat=q, grip=-1, max_steps=80, pos_tol=0.02, rot_tol=0.1)
    api.move_to(pos=far, quat=q, grip=-1, max_steps=40, pos_tol=0.01)
    for k in range(3):
        tgt = gp - 0.004 * k * h
        api.move_to(pos=tgt + 0.05 * h, quat=q, grip=-1, max_steps=50, pos_tol=0.006)
        api.move_to(pos=tgt, quat=q, grip=-1, max_steps=40, pos_tol=0.003, max_speed=0.4)
        api.gripper(True, 15)
        held = api.gripper_qpos()[0] > 0.002 and C.contacts(api, "gripper0", "obj")
        dbg(api, "pinch", bool(held))
        if held:
            break
        api.gripper(False, 8)
        api.move_to(pos=api.eef_pos() + 0.05 * h, quat=q, grip=-1, max_steps=20, pos_tol=0.01)
    for _ in range(100):
        d = recep[:2] - C.obj_pos(api)[:2]
        if np.linalg.norm(d) < 0.008:
            break
        step = d if np.linalg.norm(d) < 0.02 else 0.02 * d / np.linalg.norm(d)
        api.move_to(pos=api.eef_pos() + np.r_[step, 0.0], quat=q, grip=1, max_steps=1, pos_tol=0.0, max_speed=0.4)
    dbg(api, "slid rel recep", np.round(C.obj_pos(api) - recep, 3))
    api.gripper(False, 10)
    api.move_to(pos=api.eef_pos() + 0.12 * h, quat=q, grip=-1, max_steps=40, stop_on_success=True)
    api.move_to(pos=api.eef_pos() + 0.1 * h + np.array([0, 0, 0.12]), quat=q, grip=-1, max_steps=40, stop_on_success=True)
    dbg(api, "end", api.done, np.round(C.obj_pos(api) - recep, 3))
    api.finish()
