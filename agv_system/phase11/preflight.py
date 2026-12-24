"""Exercise manual STOP on the 2B virtual clock. No transport or hardware backend."""
import argparse
import json
from pathlib import Path

from agv_system.control import Disconnected, LockResult, Message, Obstacle, State, StopReply
from agv_system.edge import MotorDouble
from agv_system.edge.demo import Scenario, violations


EXPECTED = {
    "release": State.MANUAL_READY, "input_expiry": State.MANUAL_READY,
    "operator": State.STANDBY, "press_and_stop": State.STANDBY,
    "disconnect": State.LINK_LOST, "obstacle": State.BLOCKED,
    "lock": State.STOP_LOCKED, "lock_error": State.FAULT,
    "reply_299": State.STANDBY, "reply_300": State.FAULT,
    "wrong_id": State.FAULT, "missing": State.FAULT, "failed": State.FAULT,
}
UNCONFIRMED = {"wrong_id", "missing", "failed", "reply_300"}


def require(condition, why):
    if not condition:
        raise AssertionError(why)


def stop_inputs(s, case):
    op = "LOCK_STOP" if case in ("lock", "lock_error") else "STOP"
    stop = Message("cmd/stop", dict(op=op, command_id="end", reason="OPERATOR"))
    return {
        "release": (s.manual(3, 2),), "input_expiry": (),
        "disconnect": (Disconnected("C"),), "obstacle": (Obstacle(),),
        "press_and_stop": (s.manual(3, 2, 1., .5, True), stop),
    }.get(case, (stop,))


def one(case):
    expected = EXPECTED[case]
    s = Scenario(motor=MotorDouble())
    with s.service:
        s.mode(60, "MANUAL")
        s.step(70)
        s.frame(100, 1)
        s.step(101, s.manual(1, 1))
        s.frame(150, 2)
        old = s.manual(2, 2, 1., .5, True)
        move = s.step(151, old)
        require(s.status.state == State.MANUAL_ACTIVE and all(s.motor.pwm), "no initial movement")
        initial = s.motor.pwm
        require(move.outputs[-1].until_ms == 300, "unexpected manual expiry")
        try:
            other = Scenario(motor=s.motor, boot="duplicate")
        except RuntimeError as exc:
            if str(exc) != "motor already owned":
                raise
        else:
            other.service.close()
            raise AssertionError("second owner accepted")
        require(s.motor.pwm == initial, "duplicate owner changed output")

        # Deliver replies explicitly on the same virtual clock as the controller.
        s.motor.auto_reply = False
        at = 300 if case == "input_expiry" else 175
        cycle = s.step(at, *stop_inputs(s, case))
        req = cycle.result.stop
        require(req and req.requested_ms == at and req.deadline_ms == at + 300, "stop deadline")
        writes = [w for w in cycle.outputs if w.reason == "stop"]
        require(len(writes) == 1 and writes[0].ms == at and writes[0].stop_id == req.stop_id
                and writes[0].epoch == req.drive_epoch and not any(s.motor.pwm), "zero write")
        require(s.status.state == State.STOPPING and s.status.motor_output == "UNKNOWN",
                "premature confirmation")
        lock = cycle.result.lock_write
        require(bool(lock) == (case in ("lock", "lock_error")), "lock request")
        events = (LockResult(lock.request_id, case == "lock"),) if lock else ()
        delay = {"missing": None, "reply_299": 299, "reply_300": 300}.get(case, 1)
        if delay is not None:
            s.now = at + delay
            s.motor.reply(StopReply("old" if case == "wrong_id" else req.stop_id,
                                    "failed" if case == "failed" else "stop_returned"))
        done = at + delay if delay is not None else req.deadline_ms
        s.step(done, *events)
        if case == "wrong_id":
            require(s.status.state == State.STOPPING, "wrong response accepted")
            done = req.deadline_ms
            s.step(done)
        output = "UNKNOWN" if case in UNCONFIRMED else "ZERO_CONFIRMED"
        require((s.status.state, s.status.motor_output) == (expected, output), case)
        # Delayed duplicate of the original press must not re-arm the service.
        again = s.step(done + 1, old)
        require(not again.result.permit and s.status.state == expected and not any(s.motor.pwm),
                "stale command resumed motion")
    history = list(s.history())
    require(not violations(history) and not any(s.motor.pwm), "output contract")
    require(all(c.result.status.physical_stop == "UNKNOWN" for c in history), "physical claim")
    require(not any(any(w.pwm) for c in history if c.ms >= at for w in c.outputs),
            "motion at or after stop")
    if lock:
        records = {(r.type, r.reason) for c in history for r in c.result.records}
        require((("LOCK_STORED", "OK") if case == "lock" else
                 ("INHIBIT", "LOCK_STORAGE_FAILED")) in records, "unverified lock outcome")
    return dict(trigger_ms=at, initial_mock_pwm=initial, zero_write_ms=writes[0].ms,
                reply_injected_after_ms=delay, decision_ms=done, state=expected,
                motor_output=output, duplicate_owner_rejected=True, restarted=False)


def run():
    return dict(source="virtual_clock_motor_double", physical_stop="UNKNOWN",
                measured_braking_mm=None, motion_authorized=False, auto_local=False,
                cases={case: one(case) for case in EXPECTED})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = run()
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            json.dump(result, f, allow_nan=False, indent=2)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
