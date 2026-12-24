"""Virtual time, real 5A segmentation, synthetic position and lane policy."""

from dataclasses import replace
from queue import SimpleQueue
import unittest

import cv2
import numpy as np

from agv_system.areas import AreaObserver
from agv_system.control import Connected, Disconnected, Fault, Message, Obstacle, State, StopReply
from agv_system.edge import Frame, FrameFeed, MotorDouble, Steering
from agv_system.edge.demo import violations
from agv_system.missions import Leg, MissionRunner, MoveToArea, RouteFix, StopMatch, StopTracker


def road(i=None, x=112, hue=104, offset=0):
    hsv = np.full((224, 224, 3), (0, 0, 185), np.uint8)
    if i is not None:
        hsv[50+i*12+offset:86+i*14+offset, x-42-i:x+44+i] = (hue, 180, 175)
    hsv[:, x-5:x+5] = (0, 0, 55)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def cancel(cid="cancel"):
    return Message("cmd/stop", dict(op="STOP", reason="OPERATOR", command_id=cid))


class Run:
    def __init__(self, policy_factory=None):
        self.now = self.number = self.commands = 0
        self.tick = None
        self.frames, self.motor, self.records = FrameFeed(), MotorDouble(), SimpleQueue()
        self.path_ok = True
        self.override_pwm = None
        self.area, self.stop = "A", "A-east"
        self.adjust = lambda f: f
        self.inputs = []

        def lane(frame, speed, clock):
            self.inputs.append((frame.frame_id, speed))
            pwm = self.override_pwm or (speed, speed)
            return Steering(self.path_ok, pwm if self.path_ok else None, "test")

        self.runner = MissionRunner("B", frames=self.frames, motor=self.motor, records=self.records,
                                    clock=lambda: self.now, policy_factory=policy_factory or (lambda: lane),
                                    locate=self.locate, mock_max_pwm=.4)
        self.runner.start(locked=False, checks_ok=True)
        self.step(0, Connected("C"))
        self.step(1, self.control("CLAIM"))
        self.step(50)
        self.step(51, self.echo())
        self.step(52, self.control("OPEN_RUN", run_id="R", environment_id="test", map_version="v1"))
        self.ready("M")

    def locate(self, obs):
        # Stand-in for external verified association. Neither the lane policy
        # nor the observer receives the target, fixtures or evaluation labels.
        matches = tuple(StopMatch(self.area, self.stop, p.support_components) for p in obs.stops)
        return self.adjust(RouteFix(self.plan.leg, obs.frame_id, obs.capture_ms, True, matches))

    def step(self, ms, *events, **options):
        self.now = ms
        result = self.runner.step(*events, **options)
        for cycle in result.cycles:
            if cycle.result.tick:
                self.tick = cycle.result.tick.tick_id
        return result

    def link(self):
        return dict(boot_id="B", connection_id="C", tick_id=self.tick, session_id="S")

    def echo(self):
        return Message("link/echo", self.link())

    def control(self, op, **fields):
        self.commands += 1
        return Message("cmd/control", dict(**self.link(), op=op, command_id=f"K{self.commands}",
                                           expected_rev=self.runner.status.state_rev, **fields))

    def ready(self, mission_id):
        self.step(self.now+5, self.control("SET_MODE", run_id="R", mode="AUTO"))
        self.step(self.now+5)
        epoch = self.runner.status.drive_epoch
        leg = Leg(boot_id="B", drive_epoch=epoch, run_id="R", environment_id="test",
                  map_version="v1", segment_id="s1", direction="forward", mission_id=mission_id)
        self.plan = MoveToArea(leg, "A", "A-east", .4, 1500)
        self.frame()
        self.fix = RouteFix(leg, self.number, self.now, True)

    def command(self):
        return self.control("START_AUTO", run_id="R", mission_id=self.plan.leg.mission_id,
                            task="MOVE_TO_AREA", loss_policy="STOP", max_pwm=.4)

    def begin(self, *events):
        return self.step(self.now+1, self.command(), *events, request=self.plan, fix=self.fix)

    def frame(self, i=None, *, image=None, concurrent=()):
        self.number += 1
        now = self.now + 25
        self.frames.offer(Frame("B", self.number, now, road(i) if image is None else image))
        self.step(now)
        self.runner.wait_inference()
        return self.step(now, *concurrent)

    def approach(self):
        self.begin()
        return [self.frame(i) for i in range(7)]


class MissionTests(unittest.TestCase):
    def run_case(self):
        run = Run()

        def cleanup():
            run.runner.close()
            self.assertFalse(any(run.motor.pwm))
            cycles = []
            while not run.records.empty():
                cycles.append(run.records.get_nowait())
            self.assertEqual(violations(cycles), 0)
            self.assertFalse(any(w.reason == "rejected" for c in cycles for w in c.outputs))
        self.addCleanup(cleanup)
        return run

    def test_approach_speed_and_exact_stop_reply(self):
        r = self.run_case()
        r.motor.auto_reply = False
        steps = r.approach()
        self.assertEqual([s.phase for s in steps], [
            "ACQUIRING", "ACQUIRING", "APPROACH", "APPROACH", "SLOW", "SLOW", "STOPPING"])
        self.assertEqual(steps[-1].reason, "WAIT_STOP_OUTPUT")
        self.assertEqual([p for _, p in r.inputs], [.4]*4 + [.2]*3)
        writes = [w.pwm for s in steps for c in s.cycles for w in c.outputs]
        self.assertEqual(writes, [(.4, .4)]*2 + [(.2, .2)]*2 + [(0., 0.)]*2)
        self.assertTrue(all(s.event is None for s in steps))
        stop_id = steps[-1].cycles[-1].result.stop.stop_id
        r.motor.reply(StopReply("old", "stop_returned"))
        r.motor.reply(StopReply(stop_id, "already_stopped"))
        hold = r.step(r.now+10)
        self.assertEqual(hold.phase, "STOPPING")
        self.assertIsNone(hold.event)
        r.motor.reply(StopReply(stop_id, "already_stopped", verified=True))
        event = r.step(r.now+1).event
        self.assertEqual(event.type, "COMPLETED")
        self.assertTrue(event.zero_confirmed)
        self.assertEqual(event.physical_stop, "UNKNOWN")
        self.assertEqual(event.stop_request_id, stop_id)
        self.assertEqual(event.plan, r.plan)
        self.assertEqual(r.runner.status.state, State.STANDBY)
        self.assertNotIn("MOVE_TO_AREA", r.runner.status.capabilities)
        r.motor.reply(StopReply(stop_id, "stop_returned"))
        self.assertIsNone(r.frame(7).event)
        self.assertIsNone(r.step(r.now+1).event)

    def test_failed_and_missing_replies(self):
        for failed in [True, False]:
            r = self.run_case()
            r.motor.auto_reply = False
            req = r.approach()[-1].cycles[-1].result.stop
            if failed:
                r.motor.reply(StopReply(req.stop_id, "failed"))
            event = r.step(r.now+1 if failed else req.deadline_ms).event
            self.assertEqual((event.type, event.reason), ("ABORTED", "STOP_UNCONFIRMED"))
            self.assertFalse(event.zero_confirmed)
            self.assertEqual(r.runner.status.state, State.FAULT)

    def test_reject_unbound_and_wrong_start(self):
        for field, value in (("direction", "reverse"), ("segment_id", "other"),
                             ("mission_id", "previous"), ("environment_id", "wrong"),
                             ("map_version", "v2"), ("drive_epoch", 1), ("run_id", "old")):
            r = self.run_case()
            r.fix = replace(r.fix, leg=replace(r.plan.leg, **{field: value}))
            self.assertIsNotNone(r.begin().rejection)
            self.assertEqual(r.runner.status.state, State.AUTO_READY)
            self.assertFalse(any(r.motor.pwm))
        r = self.run_case()
        self.assertIsNotNone(r.step(90, r.command()).rejection)
        r.fix = replace(r.fix, single_line_confirmed=False)
        self.assertEqual(r.begin().rejection, "ROUTE_UNCERTAIN")
        r.fix = replace(r.fix, single_line_confirmed=True)
        r.step(r.now+200)
        self.assertEqual(r.begin().rejection, "STALE_FIX")

    def test_cancel_and_reset_do_not_reuse_hits(self):
        r = self.run_case()
        r.begin()
        for i in range(5):
            r.frame(i)
        self.assertEqual(r.motor.pwm, (.2, .2))
        self.assertEqual(r.step(r.now+1, cancel()).phase, "STOPPING")
        self.assertFalse(any(r.motor.pwm))
        self.assertEqual(r.step(r.now+1).event.type, "CANCELLED")
        r.ready("M")
        self.assertEqual(r.begin().rejection, "ID_CONFLICT")
        r.plan = replace(r.plan, leg=replace(r.plan.leg, mission_id="M2"))
        r.fix = replace(r.fix, leg=r.plan.leg)
        r.begin()
        for i in (5, 6):
            self.assertEqual(r.frame(i).phase, "ACQUIRING")
            self.assertFalse(any(r.motor.pwm))
        self.assertEqual(r.frame(7).reason, "TOO_LATE")
        self.assertEqual(r.step(r.now+1).event.type, "ABORTED")

    def test_stop_outranks_arrival_or_ack(self):
        for on_ack in (False, True):
            for command, result in ((cancel(), "CANCELLED"), (Obstacle(), "ABORTED"),
                                    (Fault("fail"), "ABORTED"), (Disconnected("C"), "ABORTED")):
                r = self.run_case()
                r.begin()
                for i in range(6):
                    r.frame(i)
                step = r.frame(6, concurrent=() if on_ack else (command,))
                self.assertIsNone(step.event)
                self.assertFalse(any(r.motor.pwm))
                ack = r.step(r.now + 1, *((command,) if on_ack else ()))
                self.assertEqual(ack.event.type, result)
                self.assertIsNone(r.step(r.now+1).event)

    def test_missing_absent_or_past_stop(self):
        r = self.run_case()
        r.plan = replace(r.plan, timeout_ms=125)
        r.begin()
        for i in [0, None, None, None]:
            self.assertIsNone(r.frame(i).event)
        self.assertEqual(r.step(r.now+25).phase, "STOPPING")
        self.assertEqual(r.step(r.now+1).event.reason, "MISSION_TIMEOUT")
        for image, reason in ((road(), "STOP_LOST"), (road(6, offset=20), "OVERSHOOT"),
                              (road(4), "RECEDING"), (road(5), "APPROACH_UNCERTAIN")):
            r = self.run_case()
            r.begin()
            for i in range(6):
                r.frame(i)
            r.frame(image=image)
            self.assertFalse(any(r.motor.pwm))
            event = r.step(r.now+1).event
            self.assertEqual((event.type, event.reason), ("ABORTED", reason))

    def test_current_frame_association_required(self):
        for adjust, reason in [
            (lambda f: None, "NO_FIX"),
            (lambda f: replace(f, frame_id=f.frame_id-1), "STALE_FIX"),
            (lambda f: replace(f, leg=replace(f.leg, direction="reverse")), "WRONG_DIRECTION"),
            (lambda f: replace(f, single_line_confirmed=False), "ROUTE_UNCERTAIN"),
            (lambda f: replace(f, matches=()), "AMBIGUOUS_STOP"),
            (lambda f: replace(f, matches=f.matches*2), "AMBIGUOUS_STOP"),
            (lambda f: replace(f, matches=(replace(f.matches[0], area_id="B"),)), "STOP_MISMATCH"),
            (lambda f: replace(f, matches=(replace(f.matches[0], stop_id="A-west"),)), "STOP_MISMATCH"),
            (lambda f: replace(f, matches=(replace(f.matches[0], support_components=(9, 8)),)),
             "STOP_MISMATCH"),
        ]:
            r = self.run_case()
            r.begin()
            for i in range(4):
                r.frame(i)
            r.adjust = adjust
            r.frame(4)
            self.assertFalse(any(r.motor.pwm))
            self.assertEqual(r.step(r.now+1).event.reason, reason)

    def test_path_loss_at_stop_cannot_complete(self):
        r = self.run_case()
        r.begin()
        for i in range(6):
            r.frame(i)
        r.path_ok = False
        r.frame(6)
        self.assertEqual(r.step(r.now+1).event.reason, "TRACK_LOST")
        self.assertEqual(r.runner.status.state, State.BLOCKED)

    def test_unresolved_area_or_competing_stops(self):
        for reason, image in [
                ("AMBIGUOUS_AREA", road(0, hue=8)),
                ("STOP_UNCERTAIN", road(0)),
                ("AMBIGUOUS_STOP", road(0))]:
            if reason == "STOP_UNCERTAIN":
                image[:, 100:124] = 185  # two stable patches, no connecting line
            elif reason == "AMBIGUOUS_STOP":
                image[126:162] = image[50:86]
            r = self.run_case()
            r.begin()
            for _ in range(3):
                result = r.frame(image=image)
                if result.phase == "STOPPING":
                    break
            self.assertEqual(result.phase, "STOPPING")
            self.assertFalse(any(r.motor.pwm))
            self.assertEqual(r.step(r.now+1).event.reason, reason)

    def test_no_completion_without_applied_slow_or_valid_final_steering(self):
        for override_at, value, reason in [
                (4, (0., 0.), "NO_SLOW_APPROACH"),
                (4, (.4, .4), "INFERENCE_ERROR"),
                (6, (float("nan"), .1), "INFERENCE_ERROR")]:
            r = self.run_case()
            r.begin()
            for i in range(7):
                if i == override_at:
                    r.override_pwm = value
                if r.frame(i).phase == "STOPPING":
                    break
            self.assertFalse(any(r.motor.pwm))
            event = r.step(r.now+1).event
            self.assertEqual((event.type, event.reason), ("ABORTED", reason))

    def test_no_start_on_invalid_tick_or_changed_map(self):
        r = self.run_case()
        original = r.plan
        r.plan = replace(original, leg=replace(original.leg, map_version="v2"))
        r.fix = replace(r.fix, leg=r.plan.leg)
        self.assertEqual(r.begin().rejection, "CONTEXT_MISMATCH")
        r.plan = original
        r.fix = replace(r.fix, leg=r.plan.leg)
        msg = r.command()
        msg.payload["tick_id"] = 999
        self.assertEqual(r.step(r.now+1, msg, request=r.plan, fix=r.fix).rejection, "STALE_TICK")
        self.assertEqual(r.runner.status.state, State.AUTO_READY)
        self.assertFalse(r.inputs)
        self.assertFalse(any(r.motor.pwm))

    def test_two_successive_missions_have_separate_ids_and_histories(self):
        r = self.run_case()
        one = r.approach()
        first = r.step(r.now+1).event
        r.step(r.now+1, r.echo())
        r.ready("M2")
        two = r.approach()
        second = r.step(r.now+1).event
        self.assertEqual([x.phase for x in one], [x.phase for x in two])
        self.assertEqual((first.type, second.type), ("COMPLETED", "COMPLETED"))
        self.assertNotEqual(first.event_id, second.event_id)
        self.assertNotEqual(first.plan.leg.drive_epoch, second.plan.leg.drive_epoch)
        self.assertIsNone(r.step(r.now+1).event)

    def test_mode_change_and_replacement_do_not_resume(self):
        r = self.run_case()
        r.begin()
        for i in range(4):
            r.frame(i)
        self.assertEqual(r.begin().rejection, "BUSY")
        switch = r.control("SET_MODE", run_id="R", mode="MANUAL")
        self.assertEqual(r.step(r.now+1, switch).phase, "STOPPING")
        self.assertEqual(r.step(r.now+1).event.type, "CANCELLED")
        self.assertEqual(r.runner.status.state, State.MANUAL_READY)
        self.assertFalse(any(r.motor.pwm))
        self.assertIsNone(r.frame(6).event)

    def test_camera_stall_or_old_inference_does_not_restart(self):
        r = self.run_case()
        r.begin()
        for i in range(3):
            r.frame(i)
        self.assertTrue(any(r.motor.pwm))
        self.assertEqual(r.step(r.now+200).phase, "STOPPING")
        self.assertEqual(r.step(r.now+1).event.type, "ABORTED")
        self.assertFalse(any(r.motor.pwm))
        self.assertEqual(r.runner.status.state, State.FAULT)

    def test_tracker_rejects_reused_frame_deadline_and_broken_history(self):
        r = self.run_case()
        obs = AreaObserver()
        stream = [obs.observe(Frame("B", i+1, 25*(i+1), road(i))) for i in range(7)]
        tracker = StopTracker(r.plan, 0)
        first = stream[0]
        tracker.update(25, first, r.locate(first))
        self.assertEqual(tracker.update(26, first, r.locate(first)).reason, "STALE_FRAME")
        self.assertEqual(tracker.update(50, stream[1], r.locate(stream[1])).phase, "ABORT")
        tracker = StopTracker(replace(r.plan, timeout_ms=25), 0)
        self.assertEqual(tracker.update(25, first, r.locate(first)).reason, "STOP_MISSING")
        tracker = StopTracker(r.plan, 0)
        for o in stream[:5]:
            d = tracker.update(o.capture_ms, o, r.locate(o))
        self.assertEqual(d.phase, "SLOW")
        point = replace(stream[5].stops[0], support_tracks=(88, 89))
        changed = replace(stream[5], stops=(point,))
        self.assertEqual(tracker.update(150, changed, r.locate(changed)).reason, "STOP_UNCERTAIN")
        self.assertEqual(tracker.update(175, stream[6], r.locate(stream[6])).phase, "ABORT")


def model_smoke(runtime):
    """Synthetic pipeline check with the pinned CPU model and a virtual AGV clock."""
    from agv_system.edge import RejoinModel

    r = Run(RejoinModel(runtime).new_policy)
    try:
        steps = r.approach()
        writes = [w.pwm for s in steps for c in s.cycles for w in c.outputs]
        event = r.step(r.now+1).event
        if (not event or event.type != "COMPLETED" or not event.zero_confirmed
                or len(writes) != 6 or not 0 < max(writes[2]) < max(writes[1])
                or max(writes[3]) > max(writes[1]) * .5 or any(map(any, writes[-2:]))):
            raise AssertionError((writes, event))
        print("synthetic BGR, mock fix, CPU v12, MotorDouble", writes, event)
    finally:
        r.runner.close()
    cycles = []
    while not r.records.empty():
        cycles.append(r.records.get_nowait())
    if violations(cycles):
        raise AssertionError("nonzero write without permit")


if __name__ == "__main__":
    import sys
    model_smoke(sys.argv[1])
