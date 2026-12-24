"""Virtual-clock regressions for screen presentation callbacks and 2B manual input."""

import unittest
from weakref import ref

from agv_system.control import State
from agv_system.edge.demo import Scenario

from . import DisplayTracker, VideoFrame
from .stream import FrameStamp


def picture(number, captured_ms=None, boot="B"):
    return VideoFrame(FrameStamp(boot, number, number if captured_ms is None else captured_ms),
                      b"renderer double")


class AsyncDisplayTest(unittest.TestCase):
    def test_twelve_ordered_completions_at_each_delay(self):
        for delay in (20, 60, 105):
            with self.subTest(delay_ms=delay):
                now = [0]
                tracker = DisplayTracker("B", clock=lambda: now[0])
                events = []
                for i in range(12):
                    frame = picture(i + 1)
                    events.append((i * 50, False, frame))
                    events.append((i * 50 + delay, True, frame))
                matched = 0
                for now[0], completion, frame in sorted(events):
                    if completion:
                        report = tracker.mark_displayed(frame)
                        fid = frame.stamp.frame_id
                        if report is not None and tracker.view_frame_id("B") == fid:
                            self.assertEqual(report.received_ms, (fid - 1) * 50)
                            self.assertEqual(report.displayed_ms, now[0])
                            matched += 1
                    else:
                        shown = tracker.displayed
                        self.assertTrue(tracker.receive(frame))
                        self.assertIs(tracker.displayed, shown)
                self.assertEqual(matched, 12)

    def test_original_receive_age_boundaries(self):
        for age in (299, 300, 301):
            with self.subTest(age_ms=age):
                now = [1000]
                tracker = DisplayTracker("B", clock=lambda: now[0])
                first, newer = picture(1), picture(2)
                self.assertTrue(tracker.receive(first))
                now[0] = 1250
                self.assertTrue(tracker.receive(newer))
                self.assertIsNone(tracker.view_frame_id("B"))
                now[0] = 1000 + age
                report = tracker.mark_displayed(first)
                if age == 299:
                    self.assertEqual(report.received_ms, 1000)
                    self.assertEqual(tracker.view_frame_id("B"), 1)
                    now[0] += 1
                else:
                    self.assertIsNone(report)
                self.assertIsNone(tracker.view_frame_id("B"))
                self.assertEqual(tracker.mark_displayed(newer).received_ms, 1250)

    def test_out_of_order_duplicate_and_other_screen_cannot_refresh_deadline(self):
        now = [0]
        tracker = DisplayTracker("B", clock=lambda: now[0])
        other_screen = DisplayTracker("B", clock=lambda: now[0])
        first, second, third = (picture(i) for i in (1, 2, 3))
        other_second = picture(2)
        self.assertTrue(tracker.receive(first))
        now[0] = 50
        self.assertTrue(tracker.receive(second))
        self.assertTrue(other_screen.receive(other_second))
        now[0] = 100
        self.assertTrue(tracker.receive(third))
        self.assertFalse(tracker.receive(picture(4, boot="other")))
        self.assertIsNone(tracker.mark_displayed(other_second))
        self.assertIsNone(other_screen.mark_displayed(second))
        self.assertIsNone(tracker.mark_displayed(picture(1)))
        self.assertIsNone(tracker.mark_displayed(picture(4, boot="other")))
        now[0] = 110
        report = tracker.mark_displayed(second)
        self.assertEqual(tracker.view_frame_id("B"), 2)
        self.assertEqual(report.received_ms, 50)
        now[0] = 111
        self.assertIsNone(tracker.mark_displayed(first))
        self.assertEqual(tracker.pending_count, 1)
        now[0] = 349
        self.assertIsNone(tracker.mark_displayed(first))
        self.assertIsNone(tracker.mark_displayed(second))
        self.assertFalse(tracker.receive(second))
        self.assertIs(tracker.displayed, report)
        self.assertEqual(tracker.view_frame_id("B"), 2)
        now[0] = 350
        self.assertIsNone(tracker.view_frame_id("B"))
        self.assertEqual(tracker.mark_displayed(third).stamp.frame_id, 3)
        self.assertEqual(tracker.view_frame_id("B"), 3)

    def test_pending_capacity_and_expiry_after_long_no_ack(self):
        now = [0]
        tracker = DisplayTracker("B", clock=lambda: now[0])
        evicted = picture(1)
        self.assertTrue(tracker.receive(evicted))
        # Faster than the transport to exercise capacity eviction before TTL.
        for fid in range(2, 10):
            now[0] += 1
            self.assertTrue(tracker.receive(picture(fid)))
        self.assertEqual(tracker.pending_count, 8)
        self.assertIsNone(tracker.mark_displayed(evicted))
        for fid in range(10, 1010):
            now[0] += 50
            frame = picture(fid)
            self.assertTrue(tracker.receive(frame))
            self.assertLessEqual(tracker.pending_count, 8)
        self.assertEqual(tracker.pending_count, 6)
        last = ref(frame)
        del frame
        self.assertIsNone(tracker.view_frame_id("B"))
        self.assertIsNotNone(last())
        now[0] += 301
        self.assertEqual(tracker.pending_count, 0)
        self.assertIsNone(last())
        recovered = picture(1010)
        self.assertTrue(tracker.receive(recovered))
        self.assertEqual(tracker.mark_displayed(recovered).stamp.frame_id, 1010)

    def test_manual_delayed_presentation_then_freeze_and_recovery(self):
        s = Scenario(boot="B")
        self.addCleanup(s.service.close)
        tracker = DisplayTracker("B", clock=lambda: s.now)
        s.mode(60, "MANUAL")
        s.step(70)
        frames = {}

        def capture(ms, fid, captured_ms=None):
            captured_ms = ms if captured_ms is None else captured_ms
            s.frame(ms, fid, capture=captured_ms)
            frames[fid] = picture(fid, captured_ms)
            self.assertTrue(tracker.receive(frames[fid]))

        def sample(ms, seq, pressed=True):
            view = tracker.view_frame_id("B")
            events = (s.manual(seq, view, float(pressed), pressed=pressed),) if view is not None else ()
            result = s.step(ms, s.echo(), *events).result
            return view, result

        for fid, ms in ((1, 100), (2, 150)):
            capture(ms, fid)
            tracker.mark_displayed(frames[fid])
            sample(ms + 1, fid, pressed=fid == 2)
        capture(200, 3)
        trace = []
        for fid in range(3, 8):
            ms = 50 * fid + 110
            # Frame 7 was captured 10 ms before arrival to test the two deadlines.
            capture(ms - 10, fid + 1, 390 if fid == 6 else None)
            s.step(ms)
            tracker.mark_displayed(frames[fid])
            view, result = sample(ms + 1, fid)
            trace.append((ms + 1, view, result.status.state,
                          result.permit.frame_id if result.permit else None, any(s.motor.pwm)))
        self.maxDiff = None
        self.assertEqual(trace, [(50 * fid + 111, fid, State.MANUAL_ACTIVE, fid, True)
                                 for fid in range(3, 8)])

        # Stop marking frames after the frame 7 callback at 460 ms.
        for fid, ms in enumerate(range(500, 651, 50), 9):
            capture(ms, fid)
            view, result = sample(ms + 1, fid)
            self.assertEqual(view, 7)
            self.assertEqual(result.permit.expires_ms, min(ms + 150, 690))
            self.assertTrue(any(s.motor.pwm))
        s.step(689)
        self.assertTrue(any(s.motor.pwm))
        s.step(690)
        self.assertEqual(tracker.view_frame_id("B"), 7)
        self.assertIsNone(s.service.result.permit)
        self.assertEqual(s.motor.pwm, (0., 0.))
        s.step(700, s.echo())
        self.assertIsNone(tracker.view_frame_id("B"))
        self.assertTrue(s.status.link_ok)
        self.assertEqual(s.status.state, State.MANUAL_READY)
        s.step(751)
        self.assertIsNone(tracker.mark_displayed(frames[8]))

        capture(800, 13)
        tracker.mark_displayed(frames[13])
        _, rejected = sample(801, 1)
        self.assertIn("NOT_ARMED", rejected.drops)
        self.assertEqual(s.motor.pwm, (0., 0.))
        capture(850, 14)
        tracker.mark_displayed(frames[14])
        _, neutral = sample(851, 2, pressed=False)
        self.assertTrue(neutral.status.manual_armed)
        capture(900, 15)
        tracker.mark_displayed(frames[15])
        _, resumed = sample(901, 3)
        self.assertEqual(resumed.permit.frame_id, 15)
        self.assertTrue(any(s.motor.pwm))
