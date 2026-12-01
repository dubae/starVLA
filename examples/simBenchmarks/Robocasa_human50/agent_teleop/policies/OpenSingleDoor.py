"""OpenSingleDoor.
Pull (open_by_pull): grasp the handle low on the bar and pull it open along the door's arc, closed
loop on the hinge angle; the hand's yaw leads the door slightly (the round bar lets the fingers
roll), which keeps the arm within reach for wide microwave doors.
Tip (open_by_tip): crack the door ~40 deg open with the handle, reach around its free edge to the
inner side and push the inner face open with the fingertips; keeps the arm clear of fixtures beside
the hinge (fridges) that can block a full pull of left-hinged cabinet doors.
Microwave -> pull. Left-hinged cabinet -> tip. Right-hinged cabinet -> pull, or (30% of attempts,
api.rng) tip with the hand tilted forward, since a fridge on the right can block the pull.
Right-hinged cabinet with a fridge right beside the hinge: the handle's arc passes over the arm's base
(the pull stalls at ~55 deg), so crack it ~40 deg with the handle and push the inner face (tip)."""
from examples.simBenchmarks.Robocasa_human50.agent_teleop.policies import _doors_common as C


def run(api):
    for d in C.doors_of(api):
        if type(api.env.door_fxtr).__name__ == "Microwave":
            C.open_by_pull(api, d)
        elif C.hinge_on_left(api, d):
            C.open_by_tip(api, d, use_rot=False, edge_margin=max(0.07, 0.6 - d.r_free))
        elif C.beside_hinge_blocked(api, d):
            C.open_by_tip(api, d, th_pull=C.np.radians(api.rng.uniform(36, 42)), use_rot=False)
        elif api.rng.random() < 0.7:
            C.open_by_pull(api, d)
        else:
            C.open_by_tip(api, d, th_pull=C.np.radians(25), fwd=0.8)
