"""Harness self-test (not a task policy): servo the eef along world axes and rotate it, print errors."""
import numpy as np
from scipy.spatial.transform import Rotation as R


def run(api):
    p0, q0 = api.eef_pos(), api.eef_quat()
    for d in ([0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]):
        tgt = p0 + np.array(d)
        ok = api.move_to(pos=tgt, quat=q0, max_steps=80)
        print("pos", d, "reached", ok, "t", api.t, "err", np.round(api.eef_pos() - tgt, 4))
        api.move_to(pos=p0, quat=q0, max_steps=80)
    qt = (R.from_euler("z", 30, degrees=True) * R.from_quat(q0)).as_quat()
    ok = api.move_to(pos=p0, quat=qt, max_steps=80)
    err = (R.from_quat(qt) * R.from_quat(api.eef_quat()).inv()).magnitude()
    print("rot z30 reached", ok, "t", api.t, "rot err deg", round(np.degrees(err), 2), "base quat", np.round(api.obs["robot0_base_quat"], 3))
