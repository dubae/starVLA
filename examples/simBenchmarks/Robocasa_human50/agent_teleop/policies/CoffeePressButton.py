"""CoffeePressButton: closed gripper tilted so the wrist stays clear of the wall cabinet,
approach the start button along the tool axis, push until the machine turns on, retract."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("_coffee_common", Path(__file__).with_name("_coffee_common.py"))
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
fwd, point_tool = C.fwd, C.point_tool


def _button(api):
    cm = api.env.coffee_machine
    gid = api.sim.model.geom_name2id(cm.naming_prefix + "start_button")
    pos = np.array(api.sim.data.geom_xpos[gid])
    n = api.sim.data.geom_xmat[gid].reshape(3, 3)[:, 2].copy()  # cylinder axis
    if n[2] < 0:
        n = -n  # outward normal (top or slanted front face)
    return pos, n / np.linalg.norm(n), cm


def run(api):
    pos, n, cm = _button(api)
    f = fwd(api)
    d = -n  # push direction; tilt towards the machine so the wrist stays low and behind
    for _ in range(20):
        if np.dot(d, f) >= 0.6:
            break
        d = d + 0.1 * f
        d /= np.linalg.norm(d)
    q = point_tool(api.eef_quat(), d)
    jit = api.rng.uniform(-0.004, 0.004, 3)
    pre = pos - 0.08 * d + jit
    api.move_to(pos=api.eef_pos() + 0.5 * (pre - api.eef_pos()), quat=q, grip=1, max_steps=40, pos_tol=0.03, rot_tol=0.1)
    api.move_to(pos=pre, quat=q, grip=1, max_steps=80, pos_tol=0.01)
    # push along the tool axis until the machine turns on
    for _ in range(60):
        if cm.get_state()["turned_on"]:
            break
        api.move_to(pos=pos + 0.03 * d, quat=q, grip=1, max_steps=1, pos_tol=0.002, max_speed=0.4)
    if getattr(api, "dbg", 0):
        m = api.sim.model
        print("push", api.t, cm.get_state()["turned_on"], np.dot(api.eef_pos() - pos, d).round(3), (api.eef_pos() - pos).round(3),
              [(m.geom_id2name(c.geom1), m.geom_id2name(c.geom2)) for c in api.sim.data.contact[:api.sim.data.ncon] if "robot0" in str(m.geom_id2name(c.geom1)) + str(m.geom_id2name(c.geom2))][:3])
    # retract back along the tool axis until success
    api.move_to(pos=api.eef_pos() - 0.2 * d, quat=q, grip=1, max_steps=60, stop_on_success=True)
    api.finish()
