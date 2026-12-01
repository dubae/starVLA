"""CloseDrawer: closed gripper pointing down and tilted ~40 deg towards the drawer (so the hand
stays clear of the counter-top overhang), fingertips placed against the front of the open
drawer's handle bar, then push straight in along the slide axis until the drawer is closed."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("_drawer_mw_common", Path(__file__).with_name("_drawer_mw_common.py"))
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)


def run(api):
    env = api.env
    dr = env.drawer
    n = C.fixture_outward(dr)
    up = np.array([0.0, 0.0, 1.0])
    beta = np.radians(40.0 + api.rng.uniform(-5, 5))
    a = -up * np.cos(beta) - n * np.sin(beta)  # fingers point down and into the drawer
    q = C.facing_quat(api, a, np.cross(up, n))
    h = api.geom_pos(dr.handle_name)
    open_dist = -float(env.sim.data.qpos[env.sim.model.joint_name2id(f"{dr.name}_slidejoint")])
    dz = api.rng.uniform(-0.01, 0.01)
    api.gripper(True, 6)
    # above the handle, in front of it
    C.servo(api, h + n * 0.08 + up * 0.10, q, steps=120, tol=0.02, grip=1)
    C.servo(api, h + n * 0.04 + up * (0.005 + dz), q, steps=60, tol=0.01, grip=1)
    # push in
    start = api.eef_pos()
    for _ in range(5):
        if api.done:
            break
        C.servo(api, start - n * (open_dist + 0.10), q, steps=40, tol=0.01, speed=0.7, grip=1)
