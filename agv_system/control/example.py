"""Run with python -B -m agv_system.control.example from the repository root."""

from dataclasses import asdict
import json

from agv_system.control import (
    BootReport, Connected, Controller, LockResult, Message, Observation, State,
    StopReply, ViewFrame,
)


def main():
    fsm = Controller("B7", mock_max_pwm=.40)
    result = fsm.step(0, BootReport(locked=False, checks_ok=True, zero_confirmed=True),
                      Connected("C2"))
    tick = result.tick

    def step(ms, *events):
        nonlocal result, tick
        result = fsm.step(ms, *events)
        tick = result.tick or tick
        # Compact JSON for inspection. No adapter is called.
        print(json.dumps({
            "ms": ms, "state": result.status.state,
            "epoch": result.status.drive_epoch, "rev": result.status.state_rev,
            "permit": asdict(result.permit) if result.permit else None,
            "stop": asdict(result.stop) if result.stop else None,
            "lock_write": asdict(result.lock_write) if result.lock_write else None,
            "acks": [asdict(a) for a in result.acks],
            "records": [asdict(e) for e in result.records],
        }))

    def link():
        return dict(boot_id=tick.boot_id, connection_id=tick.connection_id,
                    session_id="S9", tick_id=tick.tick_id)

    def control(ms, cid, op, **fields):
        body = dict(**link(), expected_rev=result.status.state_rev,
                    op=op, command_id=cid, **fields)
        step(ms, Message("cmd/control", body))

    # 3A. Synthetic round trip and separate selection / start.
    control(1, "K1", "CLAIM")
    step(50)
    step(52, Message("link/echo", link()))
    control(55, "K2", "OPEN_RUN", run_id="R31", environment_id="E1", map_version=None)
    control(60, "K3", "SET_MODE", run_id="R31", mode="AUTO")
    step(70, StopReply(result.stop.stop_id, "stop_returned"))
    assert result.status.state == State.AUTO_READY and result.permit is None
    control(80, "K4", "START_AUTO", run_id="R31", mission_id="M12", task="FOLLOW_LINE",
            max_pwm=.40, loss_policy="STOP")

    # 2B. Copy identity at capture and keep it through inference.
    for frame_id, capture in enumerate((90, 115, 140), 1):
        s = result.status
        step(capture + 5, Observation(s.boot_id, s.run_id, s.mission_id, s.drive_epoch,
                                      frame_id, capture, path_ok=True))
        assert bool(result.permit) == (frame_id == 3)
    step(150, Message("link/echo", link()))
    control(155, "K5", "SET_MODE", run_id="R31", mode="MANUAL")
    step(160, StopReply(result.stop.stop_id, "stop_returned"))
    for seq, ms in enumerate((210, 260), 1):
        step(ms, ViewFrame("B7", seq + 3, ms))
        step(ms + 2, Message("cmd/manual", dict(
            **link(), run_id="R31", drive_epoch=result.status.drive_epoch,
            seq=seq, deadman=seq == 2, throttle=.3 if seq == 2 else 0.,
            steering=0., view_frame_id=seq + 3)))
    assert result.permit.seq == 2 and result.permit.expires_ms == 410

    # 4A. Two distinct acknowledgements, then supply the mock durable value at restart.
    step(270, Message("cmd/stop", dict(op="LOCK_STOP", command_id="K6", reason="OPERATOR_LOCK")))
    write = result.lock_write
    step(280, StopReply(result.stop.stop_id, "stop_returned"))
    assert not result.acks and result.permit is None
    step(290, LockResult(write.request_id, ok=True))
    assert result.acks[0].result == "APPLIED"
    fsm = Controller("B8")
    step(0, BootReport(write.locked, True, True, interrupted_run_id="R31"))
    assert result.status.state == State.STOP_LOCKED and result.permit is None


if __name__ == "__main__":
    main()
