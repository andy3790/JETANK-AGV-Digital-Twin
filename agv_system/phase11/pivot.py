"""Isolated, finite JetBot pivot test. This module opens no devices."""
import time


def pivot(robot, direction, clock=time.monotonic, wait=time.sleep):
    """One fixed command, no remote renewals. Caller owns the exclusive motor lock."""
    if direction not in ("LEFT", "RIGHT"):
        raise ValueError("unsupported direction")
    start = clock()
    try:
        if direction == "LEFT":
            robot.left(.30)
        else:
            robot.right(.30)
        returned = clock()
        remaining = start + .60 - returned
        if remaining <= 0:
            raise TimeoutError("driver did not respond in time")
        wait(remaining)
    finally:
        robot.stop()
    stopped = clock()
    if stopped - start > .80:
        raise TimeoutError("late zero response")
    return direction, start, returned, stopped
