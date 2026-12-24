import unittest

import cv2
import numpy as np

from agv_system.areas import AreaObserver, PathEvidence
from agv_system.edge import Frame


def scene(*patches, line=False):
    hsv = np.full((224, 224, 3), (0, 0, 185), dtype=np.uint8)
    for hue, x0, y0, x1, y1 in patches:
        hsv[y0:y1, x0:x1] = (hue, 180, 175)
    if line:
        hsv[:, 107:117] = (0, 0, 55)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def frame(number, pixels, stamp=None, boot="synthetic"):
    return Frame(boot, number, stamp if stamp is not None else number * 50, pixels)


def path(frame, reverse=False, x=112):
    points = tuple((x, y) for y in range(0, 224, 10))
    return PathEvidence(frame.boot_id, frame.frame_id, frame.capture_ms,
                        points[::-1] if reverse else points)


def observe_frames(images, use_path):
    observer = AreaObserver()
    results = []
    for number, image in enumerate(images, 1):
        f = frame(number, image)
        results.append(observer.observe(f, path(f) if use_path else None))
    return results


class ObserverTest(unittest.TestCase):
    def test_geometry_and_same_color_components(self):
        observer = AreaObserver()
        pixels = scene((102, 20, 20, 60, 50), (102, 140, 99, 200, 130))
        outputs = [observer.observe(frame(i, pixels)) for i in range(1, 5)]
        self.assertEqual([len(o.areas) for o in outputs], [2] * 4)
        first = outputs[0].areas[0]
        self.assertEqual(first.color, "blue")
        self.assertEqual(first.bounds_px, (20, 20, 59, 49))
        self.assertEqual(set(first.outline_px), {(20, 20), (59, 20), (20, 49), (59, 49)})
        self.assertEqual(first.center_px, (39.5, 34.5))
        self.assertAlmostEqual(first.visible_ratio, 1200 / 224**2)
        self.assertEqual(first.outline_fill, 1.)
        self.assertEqual([tuple(a.stable for a in o.areas) for o in outputs],
                         [(False, False), (False, False), (True, True), (True, True)])
        self.assertEqual(len({a.track_id for a in outputs[-1].areas}), 2)
        self.assertEqual([a.track_id for a in outputs[0].areas], [a.track_id for a in outputs[-1].areas])
        self.assertTrue(all(a.area_id is None for a in outputs[-1].areas))

    def test_forward_reverse_and_visible_passing(self):
        # Opposite headings see the color sequence in opposite orders.
        # In both headings each patch approaches in the camera's own coordinates.
        for opposite, colors in enumerate(((15, 104), (104, 15))):
            observer = AreaObserver()
            for index, hue in enumerate(colors):
                for j in range(9):
                    img = scene((hue, 70-j, 50+j*12, 156+j, 86+j*14), line=True)
                    if opposite:
                        img = img[:, ::-1]
                    f = frame(1+index*12+j, img)
                    x = 111 if opposite else 112
                    result = observer.observe(f, path(f, reverse=bool(opposite), x=x))
                    if j == 4:
                        self.assertEqual(len(result.stops), 1)
                        self.assertEqual(result.stops[0].motion, "approaching")
                    if j == 8:
                        stop = result.stops[0]
                        self.assertEqual(stop.color, "orange" if hue == 15 else "blue")
                        self.assertEqual(stop.motion, "passing")
                        self.assertEqual(stop.center_px[0], x)
                        self.assertEqual(len(set(stop.support_components)), 2)
                        self.assertIsNone(stop.stop_id)
                blank = frame(10+index*12, scene(line=True))
                result = observer.observe(blank, path(blank))
                self.assertEqual(result.areas, ())
                self.assertEqual(result.stops, ())

    def test_image_recession(self):
        observer = AreaObserver()
        for i in range(6):
            j = 8-i
            f = frame(i+1, scene((61, 70-j, 47+j*12, 156+j, 83+j*14), line=True))
            result = observer.observe(f, path(f))
        self.assertEqual(result.stops[0].motion, "receding")

    def test_occlusion_split_and_clipping_break_continuity(self):
        observer = AreaObserver()
        original = scene((65, 45, 60, 170, 155))
        old = [observer.observe(frame(i, original)) for i in (1, 2, 3)][-1].areas[0]
        hidden = original.copy()
        hidden[80:140, 82:132] = 185
        partial = observer.observe(frame(4, hidden)).areas[0]
        self.assertEqual(partial.boundary, "interrupted")
        self.assertLess(partial.outline_fill, .86)
        self.assertEqual(len(partial.holes_px), 1)
        self.assertIsNone(partial.track_id)
        self.assertNotEqual(observer.observe(frame(5, original)).areas[0].track_id, old.track_id)
        split = original.copy()
        split[:, 100:112] = 185
        pieces = observer.observe(frame(6, split)).areas
        self.assertEqual(len({a.track_id for a in pieces}), 2)
        self.assertFalse(any(a.stable for a in pieces))
        merged = observer.observe(frame(7, original)).areas[0]
        self.assertNotIn(merged.track_id, {a.track_id for a in pieces})
        clipped = observer.observe(frame(8, scene((65, 0, 65, 100, 224)))).areas[0]
        self.assertEqual(clipped.clipped_edges, ("left", "bottom"))
        self.assertIsNone(clipped.outline_fill)
        self.assertIsNone(clipped.track_id)
        self.assertEqual(clipped.motion, "unknown")

    def test_split_and_merge_reset_only_the_affected_flanks(self):
        original = scene((65, 45, 80, 173, 140), line=True)
        cuts = {"left_asymmetric": ((60, 66),), "left_balanced": ((74, 78),),
                "right_asymmetric": ((152, 158),), "right_balanced": ((143, 147),),
                "both": ((60, 66), (152, 158))}
        for use_path in (False, True):
            for name, spans in cuts.items():
                with self.subTest(use_path=use_path, split=name):
                    split = original.copy()
                    for lo, hi in spans:
                        split[70:153, lo:hi] = 185
                    _, _, tracked, cut, joined, waiting, reacquired = observe_frames(
                        [original]*3 + [split] + [original]*3, use_path)
                    self.assertEqual(tracked.stops[0].support_tracks, (1, 2))
                    self.assertEqual(len(cut.areas), 2 + len(spans))
                    affected_left = any(lo < 107 for lo, _ in spans)
                    affected_right = any(lo > 117 for lo, _ in spans)
                    for output in (cut, joined):
                        self.assertEqual(output.stops, ())
                        for a in output.areas:
                            affected = affected_left if a.center_px[0] < 112 else affected_right
                            previous_id = 1 if a.center_px[0] < 112 else 2
                            self.assertEqual(a.stable, not affected)
                            if affected:
                                self.assertNotIn(a.track_id, (1, 2))
                                self.assertEqual(a.motion, "unknown")
                            else:
                                self.assertEqual(a.track_id, previous_id)
                            self.assertIsNone(a.area_id)
                    self.assertEqual(waiting.stops, ())
                    self.assertEqual(len(reacquired.stops), 1)
                    stop = reacquired.stops[0]
                    self.assertEqual(stop.support_tracks, tuple(a.track_id for a in joined.areas))
                    self.assertEqual(stop.motion, "unknown")
                    self.assertIsNone(stop.stop_id)

    def test_merge_resets_fragments_even_after_split_stabilizes(self):
        original = scene((65, 45, 80, 173, 140), line=True)
        split = original.copy()
        split[70:153, 60:66] = 185
        for use_path in (False, True):
            with self.subTest(use_path=use_path):
                outputs = observe_frames([original]*3 + [split]*3 + [original]*3, use_path)
                fragment_stop = outputs[5].stops[0]
                self.assertNotEqual(fragment_stop.support_tracks[0], outputs[2].stops[0].support_tracks[0])
                self.assertEqual(outputs[6].stops, ())
                self.assertEqual(outputs[7].stops, ())
                self.assertNotEqual(outputs[8].stops[0].support_tracks[0], fragment_stop.support_tracks[0])
                self.assertEqual(outputs[8].stops[0].support_tracks[1], fragment_stop.support_tracks[1])

    def test_nearby_independent_same_color_stop_keeps_tracking(self):
        original = scene((65, 45, 80, 173, 140), (65, 46, 146, 171, 206), line=True)
        split = original.copy()
        split[70:144, 60:66] = 185
        for use_path in (False, True):
            with self.subTest(use_path=use_path):
                _, _, tracked, cut, joined, waiting, reacquired = observe_frames(
                    [original]*3 + [split] + [original]*3, use_path)
                self.assertEqual(len(tracked.stops), 2)
                far, near = sorted(tracked.stops, key=lambda s: s.center_px[1])
                self.assertTrue(set(far.support_tracks).isdisjoint(near.support_tracks))
                for output in (cut, joined, waiting):
                    self.assertEqual([s.support_tracks for s in output.stops], [near.support_tracks])
                self.assertEqual(len(reacquired.stops), 2)

    def test_motion_rejects_area_or_position_reversals(self):
        cases = (
            ("peak", (156, 160, 164, 168, 172), (36, 36, 36, 56, 40)),
            ("dip", (156, 160, 164, 168, 172), (36, 36, 36, 28, 40)),
            ("receding_dip", (172, 168, 164, 160, 156), (40, 40, 40, 28, 36)),
            ("receding_peak", (172, 168, 164, 160, 156), (40, 40, 40, 56, 36)),
            ("position_reversal", (156, 160, 164, 174, 172), (36, 36, 36, 38, 40)),
            ("constant_area", (156, 160, 164, 168, 172), (36, 36, 36, 36, 36)),
        )
        for use_path in (False, True):
            for name, centers, heights in cases:
                with self.subTest(use_path=use_path, motion=name):
                    images = [scene((65, 65, y-h//2, 155, y+h//2), line=True)
                              for y, h in zip(centers, heights)]
                    result = observe_frames(images, use_path)[-1]
                    self.assertEqual([a.motion for a in result.areas], ["unknown", "unknown"])
                    self.assertEqual([s.motion for s in result.stops], ["unknown"])

    def test_motion_positive_trends_small_jitter_and_row_boundary(self):
        cases = (
            ("row169", (153, 157, 161, 165, 169), (36, 36, 36, 38, 40), "approaching", "approaching"),
            ("row170", (154, 158, 162, 166, 170), (36, 36, 36, 38, 40), "approaching", "passing"),
            ("row171", (155, 159, 163, 167, 171), (36, 36, 36, 38, 40), "passing", "passing"),
            ("receding", (172, 168, 164, 160, 156), (40, 40, 40, 38, 36), "receding", "receding"),
            ("small_dip", (142, 146, 150, 154, 158), (80, 80, 80, 79, 86), "approaching", "approaching"),
            ("small_peak", (158, 154, 150, 146, 142), (80, 80, 80, 81, 74), "receding", "receding"),
        )
        for use_path in (False, True):
            for name, centers, heights, area_motion, stop_motion in cases:
                with self.subTest(use_path=use_path, motion=name):
                    images = [scene((65, 65, y-h//2, 155, y-h//2+h), line=True)
                              for y, h in zip(centers, heights)]
                    result = observe_frames(images, use_path)[-1]
                    self.assertEqual([a.motion for a in result.areas], [area_motion]*2)
                    self.assertEqual([s.motion for s in result.stops], [stop_motion])

    def test_red_orange_guards_and_purple(self):
        patches = [(h, i*35+2, 24, i*35+28, 80) for i, h in enumerate((178, 3, 8, 15, 128))]
        pieces = AreaObserver().observe(frame(1, scene(*patches))).areas
        self.assertEqual([a.color for a in pieces], ["red", "red", None, "orange", "purple"])
        self.assertEqual(pieces[2].possible_colors, ("red", "orange"))
        self.assertIsNone(pieces[2].track_id)
        img = scene((4, 50, 50, 85, 100), (15, 85, 50, 140, 100), line=True)
        observer = AreaObserver()
        for i in range(1, 5):
            f = frame(i, img)
            result = observer.observe(f, path(f))
        self.assertTrue(any(a.color is None for a in result.areas))
        self.assertEqual(result.stops, ())

    def test_path_must_be_current_and_supported_by_visible_ink(self):
        observer = AreaObserver()
        pixels = scene((15, 65, 45, 159, 100), line=True)
        for i in range(1, 4):
            observer.observe(frame(i, pixels))
        f = frame(4, pixels)
        self.assertEqual(observer.observe(f, path(frame(3, pixels))).stop_evidence, "path_frame_mismatch")
        f = frame(5, pixels)
        self.assertEqual(observer.observe(f).line_source, "local_ink")
        f = frame(6, pixels)
        self.assertEqual(observer.observe(f, path(f, x=223.9)).stop_evidence, "path_invalid")
        f = frame(7, pixels)
        self.assertEqual(observer.observe(f, path(f, x=106)).stop_evidence, "no_supported_point")
        f = frame(8, pixels)
        self.assertEqual(observer.observe(f, path(f)).stop_evidence, "observed")

    def test_simultaneous_distinct_stop_candidates_are_preserved(self):
        observer = AreaObserver()
        img = scene((27, 65, 31, 158, 80), (27, 69, 110, 164, 159), line=True)
        for i in range(1, 4):
            f = frame(i, img)
            result = observer.observe(f, path(f))
        self.assertEqual(len(result.stops), 2)
        self.assertEqual(len({track for s in result.stops for track in s.support_tracks}), 4)

    def test_bgr_only_stop_candidate_and_in_view_branch(self):
        observer = AreaObserver()
        img = scene((15, 65, 45, 159, 100), line=True)
        for i in range(1, 4):
            result = observer.observe(frame(i, img))
        self.assertEqual(result.line_source, "local_ink")
        self.assertEqual(result.stops[0].center_px[0], 111)
        branch = img.copy()
        branch[105:218, 55:64] = 55
        result = observer.observe(frame(4, branch))
        self.assertEqual(len(result.areas), 2)
        self.assertEqual(result.stops, ())
        self.assertEqual(result.stop_evidence, "local_line_unavailable")

    def test_gap_duplicate_and_unmarked_frames(self):
        observer = AreaObserver()
        pixels = scene((65, 30, 40, 90, 100))
        first = observer.observe(frame(1, pixels))
        for bad in (frame(1, pixels, 80), frame(2, pixels, 50),
                    frame(2, pixels, 40), frame(2, pixels, boot="other")):
            with self.assertRaises(ValueError):
                observer.observe(bad)
        skipped = observer.observe(frame(3, pixels))
        self.assertEqual(skipped.areas[0].track_id, first.areas[0].track_id)
        late = observer.observe(frame(20, pixels))
        self.assertNotEqual(late.areas[0].track_id, first.areas[0].track_id)
        blank = observer.observe(frame(21, scene(line=True)))
        self.assertEqual((blank.areas, blank.stops), ((), ()))
        self.assertNotEqual(observer.observe(frame(22, pixels)).areas[0].track_id, late.areas[0].track_id)


if __name__ == "__main__":
    unittest.main()
