"""OpenDoubleDoor: crack each door ~25-40 deg open with its handle, then reach around the free edge
into the cabinet's centre (the doors' inner side) and push the door fully open from inside.
The robot's elbow sits on its left, so the left door is pushed with the fingertips pointing at its
inner face (open_by_tip), the right door with the hand pointing into the cabinet and sweeping
towards the hinge (open_by_wiper); doing the left door first keeps the right door's handle free."""
from examples.simBenchmarks.Robocasa_human50.agent_teleop.policies import _doors_common as C


def run(api):
    doors = sorted(C.doors_of(api), key=lambda d: not C.hinge_on_left(api, d))
    for d in doors:
        if C.hinge_on_left(api, d):
            C.open_by_tip(api, d)
        else:
            C.open_by_tip(api, d, th_pull=C.np.radians(25), fwd=getattr(api, "fwd", 0.8))
