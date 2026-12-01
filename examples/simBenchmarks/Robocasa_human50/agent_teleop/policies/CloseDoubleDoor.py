"""CloseDoubleDoor: both doors are pushed shut on their outer faces, reached by passing the hand under
the door's bottom edge next to its hinge. Left door first (sweep), then the right door: the hand turns to point up (the forearm,
which comes from the robot's left, must stay below the door) and pushes the outer face along the arc
(close_by_up). Left door: the hand points into the cabinet, rises next to the hinge and sweeps across
the cabinet front, its side pushing the door shut (close_by_sweep)."""
from examples.simBenchmarks.Robocasa_human50.agent_teleop.policies import _doors_common as C


def run(api):
    for d in sorted(C.doors_of(api), key=lambda d: not C.hinge_on_left(api, d)):
        if C.hinge_on_left(api, d) and not getattr(api, "upleft", False):
            C.close_by_sweep(api, d)
        else:
            C.close_by_up(api, d)
