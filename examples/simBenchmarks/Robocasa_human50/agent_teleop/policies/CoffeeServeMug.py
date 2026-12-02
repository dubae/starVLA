"""CoffeeServeMug: pinch the mug handle's outer bar and drag the mug off the coffee machine's drip
tray onto a free counter spot (found by raycasting the counter), release, retract.

Grasp: fingers close tangentially around the handle's outer bar. If the space above the handle is
free the gripper points down; otherwise (portafilter / overhang above the mug) the gripper is held
horizontally, pointing at the mug, so the hand stays below the overhang."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("_coffee_common", Path(__file__).with_name("_coffee_common.py"))
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)


TILT = np.radians(30)


def dbg(api, *a):
    if getattr(api, "dbg", 0):
        print(api.t, *a)


def run(api):
    env = api.env
    f = C.fwd(api)
    left = np.array([-f[1], f[0], 0.0])
    g = C.mug_geometry(api)
    bid = env.obj_body_id["obj"]
    recep = api.site_pos(env.coffee_machine.naming_prefix + "receptacle_place_site")
    h = np.r_[g["h"], 0.0]
    t = np.cross([0, 0, 1.0], h)
    gp = g["hp"].copy()
    gp[2] = max(gp[2], g["hz"][1] - 0.012)
    # is the space above the handle free for a top-down hand?
    # (tilted hand: its box sits ~4 cm outwards and 3-12 cm above the grip point)
    strip = [gp + s * t + (0.035 + rr) * h + np.array([0, 0, 0.03]) for s in (-0.09, -0.045, 0, 0.045, 0.09) for rr in (-0.025, 0.025)]
    topdown = C.clear_above(api, strip, 0.12, bid)
    if topdown:
        # pointing down and 30 deg inwards: the hand leans outwards, clear of the rim
        q = C.grasp_quat(api.eef_quat(), t, -np.cos(TILT) * np.array([0, 0, 1.0]) - np.sin(TILT) * h)
    else:
        gp[2] = 0.5 * (g["hz"][0] + g["hz"][1])
        q = C.grasp_quat(api.eef_quat(), t, -h)
    gp[:2] += api.rng.uniform(-0.002, 0.002, 2)
    dbg(api, "h ang rel fwd", int(np.degrees(np.arctan2(np.cross(f, h)[2], f @ h))), "topdown", topdown)
    # approach from far outside the handle, then slide in radially; retry if the pinch closed on nothing
    far = gp + 0.16 * h
    api.move_to(pos=far + np.array([0, 0, 0.06]), quat=q, grip=-1, max_steps=100, pos_tol=0.02, rot_tol=0.1)
    api.move_to(pos=far, quat=q, grip=-1, max_steps=40, pos_tol=0.01)
    for k in range(3):
        tgt = gp - 0.004 * k * h
        api.move_to(pos=tgt + 0.05 * h, quat=q, grip=-1, max_steps=50, pos_tol=0.006)
        api.move_to(pos=tgt, quat=q, grip=-1, max_steps=40, pos_tol=0.003, max_speed=0.4)
        dbg(api, "grasp err", (api.eef_pos() - tgt).round(3), C.contacts(api, "gripper0", "")[:3])
        api.gripper(True, 15)
        held = api.gripper_qpos()[0] > 0.002 and C.contacts(api, "gripper0", "obj")
        dbg(api, "closed", bool(held), api.gripper_qpos().round(3))
        if held:
            break
        api.gripper(False, 8)
        api.move_to(pos=api.eef_pos() + 0.05 * h, quat=q, grip=-1, max_steps=20, pos_tol=0.01)
    # where to put it: nearest free counter spot behind / beside the machine
    c0 = C.obj_pos(api)
    dirs = [-f, -f - 0.6 * left, -f + 0.6 * left, -f - 1.7 * left, -f + 1.7 * left]
    dirs = [d / np.linalg.norm(d) for d in dirs]
    hs = 1.0 if h @ left > 0 else -1.0  # prefer the handle side (the mug trails the handle)
    dirs = sorted(dirs, key=lambda d: -hs * (d @ left))  # handle side first
    spot, zc = None, None
    for dset in (dirs[:3], dirs[3:]):  # handle-side directions first
        spot, zc = C.landing_spot(api, g["c"], 0.075, env.counter.name, dset, np.arange(0.12, 0.36, 0.02), bid, z_from=recep[2] + 0.03)
        if spot is not None:
            break
    if spot is None:
        spot, zc = c0[:2] - 0.25 * f[:2], recep[2] - 0.06
    dbg(api, "spot rel c (f,l)", np.round([(spot - g["c"]) @ f[:2], (spot - g["c"]) @ left[:2]], 3))
    # drag: keep the eef-to-mug offset, move the mug centre over the spot (slightly lifted)
    for _ in range(4):
        off = api.eef_pos() - C.obj_pos(api)
        tgt = np.r_[spot, 0] + np.r_[off[:2], 0]
        tgt[2] = api.eef_pos()[2] + 0.01
        api.move_to(pos=tgt, quat=q, grip=1, max_steps=40, max_speed=0.5, pos_tol=0.01)
        if np.linalg.norm(C.obj_pos(api)[:2] - spot) < 0.02:
            break
    dbg(api, "dragged", np.round(C.obj_pos(api)[:2] - spot, 3), "dz", round(C.obj_pos(api)[2] - c0[2], 3))
    # lower until the mug rests on the counter
    for _ in range(30):
        if C.contacts(api, "obj", env.counter.name):
            break
        api.move_to(pos=api.eef_pos() + np.array([0, 0, -0.01]), quat=q, grip=1, max_steps=1, pos_tol=0.0, max_speed=0.3)
    api.gripper(False, 10)
    api.move_to(pos=api.eef_pos() + 0.07 * h + np.array([0, 0, 0.02]), quat=q, grip=-1, max_steps=30, stop_on_success=True)
    api.move_to(pos=api.eef_pos() + np.array([0, 0, 0.2]) + 0.05 * h, quat=q, grip=-1, max_steps=60, stop_on_success=True)
    dbg(api, "end", api.done, "counter contact", bool(C.contacts(api, "obj", env.counter.name)))
    api.finish()
