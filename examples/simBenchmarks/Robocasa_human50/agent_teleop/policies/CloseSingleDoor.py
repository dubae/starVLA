"""CloseSingleDoor (wall cabinet or wall-mounted microwave): reach the open door's outer face by passing
the hand under the door's bottom edge next to the hinge. Left-hinged doors: the hand points into the
fixture, rises beside the hinge and sweeps across the front pushing the door, then finishes with the
fingertips on the outer face (close_by_sweep). Right-hinged doors: the hand turns to point up (the
forearm from the robot's left stays below the door) and pushes the outer face shut (close_by_up).
A fridge right beside the hinge blocks that path: the hand then passes under the door near its free
edge and pushes the outer face shut with the fingertips (close_outer_edge)."""
from examples.simBenchmarks.Robocasa_human50.agent_teleop.policies import _doors_common as C


def run(api):
    for d in C.doors_of(api):
        if C.beside_hinge_blocked(api, d):
            C.close_outer_edge(api, d)
        elif C.hinge_on_left(api, d):
            C.close_by_sweep(api, d)
        else:
            C.close_by_up(api, d)
