from contextlib import contextmanager
from queue import SimpleQueue
import socket
from threading import Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from agv_system.control import State
from agv_system.edge import DriveService, Frame, FrameFeed, MotorDouble
from agv_system.edge.demo import Scenario

from . import DisplayTracker, VideoFrame, VideoPublisher, VideoReceiver
from .stream import CameraStream, FrameStamp, JPEG_LIMIT, METADATA_LIMIT, REQUEST, SIZES


@contextmanager
def server_once(response):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(1)
        errors = []

        def serve():
            try:
                conn, _ = listener.accept()
                with conn:
                    conn.settimeout(1)
                    if conn.recv(1) != REQUEST:
                        raise AssertionError("missing pull request")
                    response(conn)
            except Exception as exc:
                errors.append(exc)

        thread = Thread(target=serve)
        thread.start()
        try:
            yield VideoReceiver(listener.getsockname())
        finally:
            thread.join()
            if errors:
                raise errors[0]


class StreamTest(unittest.TestCase):
    def test_persistent_viewer_discards_expired_credit_and_reopens(self):
        class Source:
            number = 0

            def poll(self):
                self.number += 1
                return Frame("boot", self.number, 0, np.zeros((224, 224, 3), np.uint8))

        with VideoPublisher(Source(), clock=lambda: 0, peer="127.0.0.1") as pub:
            viewer = CameraStream(pub.address)
            try:
                first = viewer.pull()
                conn = viewer.conn
                second = viewer.pull()
                self.assertIs(conn, viewer.conn)
                self.assertGreater(second.stamp.frame_id, first.stamp.frame_id)
                self.assertEqual(len(viewer.deadlines), 2)
                viewer.deadlines[0] = monotonic() - 1
                with self.assertRaises(TimeoutError):
                    viewer.pull()
                self.assertIsNone(viewer.conn)
                self.assertGreater(viewer.pull().stamp.frame_id, second.stamp.frame_id)
            finally:
                viewer.close()

    def test_2b_latest_only_and_exact_metadata(self):
        bgr = np.zeros((224, 224, 3), np.uint8)
        bgr[:, :, 2] = 130
        feed, records = FrameFeed(), SimpleQueue()
        now = [0]
        with DriveService("boot", frames=feed, motor=MotorDouble(), records=records,
                          clock=lambda: now[0], policy_factory=None) as drive, \
                VideoPublisher(drive.subscribe(), clock=lambda: now[0]) as publisher:
            drive.start(locked=False, checks_ok=True)
            receiver = VideoReceiver(publisher.address)
            self.assertIsNone(receiver.pull())
            for n in (12, 21, 45):
                now[0] = capture = n
                precise = (capture + .125) / 1000
                frame = Frame("boot", n, capture, bgr, n * 123, precise)
                feed.offer(frame)
                cycle = drive.step()
                self.assertEqual(cycle.view.frame_id, n)
            arrived = receiver.pull()
            self.assertEqual(arrived.stamp, FrameStamp("boot", 45, capture, 45 * 123, precise))
            self.assertEqual(arrived.decode_rgb().size, (224, 224))
            self.assertGreater(arrived.decode_rgb().getpixel((0, 0))[0], 120)
            self.assertFalse(frame.bgr.flags.writeable)
            np.testing.assert_array_equal(frame.bgr, bgr)
            sleep(.06)
            self.assertIsNone(receiver.pull())
            self.assertEqual(publisher.stats.max_in_flight, 1)
            self.assertEqual(publisher.stats.sent, 1)
            self.assertEqual(publisher.stats.polled, 1)

    def test_partial_frame_is_discarded(self):
        meta = b'{"boot_id":"B","frame_id":1,"capture_ms":0}'
        with server_once(lambda conn: conn.sendall(SIZES.pack(len(meta), 10) + meta + b"abc")) as client:
            with self.assertRaises(EOFError):
                client.pull()

    def test_oversize_before_body_read(self):
        for sizes in ((METADATA_LIMIT + 1, 10), (10, JPEG_LIMIT + 1), (0, 10)):
            with self.subTest(sizes=sizes), server_once(lambda c: c.sendall(SIZES.pack(*sizes))) as client:
                with self.assertRaisesRegex(ValueError, "size limits"):
                    client.pull()

    def test_deadline_covers_partial_header(self):
        def blocked(conn):
            conn.sendall(b"\x00")
            sleep(.4)

        with server_once(blocked) as client:
            with self.assertRaises(TimeoutError):
                client.pull()

    def test_fragmented_header_receive_success_and_bad_dimensions(self):
        meta = b'{"boot_id":"B","frame_id":1,"capture_ms":0}'
        _, jpeg = cv2.imencode(".jpg", np.zeros((32, 32, 3), np.uint8))
        header = SIZES.pack(len(meta), jpeg.nbytes)

        def fragmented(conn):
            conn.sendall(header[:1])
            sleep(.01)
            conn.sendall(header[1:] + meta + jpeg.tobytes())

        with server_once(fragmented) as client:
            frame = client.pull()
        self.assertEqual(frame.stamp, FrameStamp("B", 1, 0))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            frame.decode_rgb()

    def test_stale_publisher_frame_and_recovery_after_idle_connection(self):
        frame = Frame("B", 1, 0, np.zeros((224, 224, 3), np.uint8))

        class Source:
            def poll(self):
                return frame

        with VideoPublisher(Source(), clock=lambda: 200) as publisher:
            with socket.create_connection(publisher.address):
                end = monotonic() + 2
                while not publisher.stats.socket_failures and monotonic() < end:
                    sleep(.005)
                self.assertEqual(publisher.stats.socket_failures, 1)
            self.assertIsNone(VideoReceiver(publisher.address).pull())
            self.assertEqual(publisher.stats.stale, 1)
            self.assertEqual(publisher.stats.sent, 0)

    def test_encoder_cannot_send_oversize_jpeg(self):
        class Source:
            def poll(self):
                return Frame("B", 1, 0, np.zeros((224, 224, 3), np.uint8))

        oversized = np.empty(JPEG_LIMIT + 1, np.uint8)
        with patch.object(cv2, "imencode", return_value=(True, oversized)), \
                VideoPublisher(Source(), clock=lambda: 0) as publisher:
            self.assertIsNone(VideoReceiver(publisher.address).pull())
            self.assertEqual(publisher.stats.encode_rejected, 1)
            self.assertEqual(publisher.stats.jpeg_bytes, 0)


class DisplayTest(unittest.TestCase):
    def video_frame(self, number, stamp, boot="B"):
        return VideoFrame(FrameStamp(boot, number, stamp), b"jpeg double")

    def test_received_presented_duplicates_and_local_clock_boundary(self):
        now = [4200]
        tracker = DisplayTracker("B", clock=lambda: now[0])
        first, second = self.video_frame(10, 150000), self.video_frame(11, 150001)
        self.assertTrue(tracker.receive(first))
        self.assertIsNone(tracker.view_frame_id("B"))
        self.assertIsNone(tracker.mark_displayed(self.video_frame(10, 150000)))
        self.assertEqual(tracker.mark_displayed(first).stamp.frame_id, 10)
        self.assertTrue(tracker.receive(second))
        self.assertEqual(tracker.received.frame_id, 11)
        self.assertEqual(tracker.displayed.stamp.frame_id, 10)
        self.assertFalse(tracker.receive(self.video_frame(1, 10, "new-boot")))
        self.assertFalse(tracker.receive(first))
        self.assertIsNone(tracker.view_frame_id("new-boot"))
        now[0] = 4499
        self.assertEqual(tracker.view_frame_id("B"), 10)
        now[0] = 4500
        self.assertIsNone(tracker.view_frame_id("B"))
        self.assertIsNone(tracker.mark_displayed(second))
        self.assertTrue(tracker.receive(self.video_frame(12, 150002)))
        self.assertIsNone(tracker.mark_displayed(second))

    def test_frozen_picture_with_fresh_camera_and_echo_stops_motor_double(self):
        s = Scenario(boot="B")
        self.addCleanup(s.service.close)
        tracker = DisplayTracker("B", clock=lambda: s.now)
        s.mode(60, "MANUAL")
        s.step(70)
        for number, ms in ((1, 100), (2, 150)):
            s.frame(ms, number)
            preview = self.video_frame(number, ms)
            self.assertTrue(tracker.receive(preview))
            tracker.mark_displayed(preview)
            s.step(ms + 1, s.manual(number, tracker.view_frame_id("B"),
                                   float(number == 2), pressed=number == 2), s.echo())
        self.assertTrue(any(s.motor.pwm))
        # The display stops confirming new frames. Joystick and echo still renew.
        for number, ms in enumerate(range(200, 451, 50), 3):
            s.frame(ms, number)
            self.assertTrue(tracker.receive(self.video_frame(number, ms)))
            if ms < 450:
                result = s.step(ms + 1, s.manual(number, tracker.view_frame_id("B"),
                                                 1., pressed=True), s.echo()).result
                self.assertEqual(result.permit.expires_ms, min(ms + 150, 450))
        self.assertIsNone(tracker.view_frame_id("B"))
        self.assertTrue(s.status.link_ok)
        self.assertEqual(s.motor.pwm, (0., 0.))
        self.assertIsNone(s.service.result.permit)
        s.step(451)
        self.assertEqual(s.status.state, State.MANUAL_READY)
        # A recovered picture and a held button still cannot rearm.
        s.frame(500, 9)
        recovered = self.video_frame(9, 500)
        tracker.receive(recovered)
        tracker.mark_displayed(recovered)
        self.assertIn("NOT_ARMED", s.step(501, s.manual(1, tracker.view_frame_id("B"),
                                                       1., pressed=True), s.echo()).result.drops)
        self.assertEqual(s.motor.pwm, (0., 0.))
        s.frame(550, 10)
        neutral = self.video_frame(10, 550)
        tracker.receive(neutral)
        tracker.mark_displayed(neutral)
        s.step(551, s.manual(2, tracker.view_frame_id("B")), s.echo())
        self.assertTrue(s.status.manual_armed)
        s.frame(600, 11)
        fresh = self.video_frame(11, 600)
        tracker.receive(fresh)
        tracker.mark_displayed(fresh)
        s.step(601, s.manual(3, tracker.view_frame_id("B"), 1., pressed=True), s.echo())
        self.assertTrue(any(s.motor.pwm))


if __name__ == "__main__":
    unittest.main()
