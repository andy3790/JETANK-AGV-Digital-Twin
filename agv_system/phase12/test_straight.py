import unittest

import numpy as np

from .straight import scan, offsets, orange_heading


class ScanTests(unittest.TestCase):
    def test_visible_tracks_and_tape_are_independent(self):
        frame = np.full((720, 1280, 3), 200, dtype=np.uint8)
        frame[136:548, 279:299] = 0
        frame[233:392, 337:355] = 0
        frame[180:330, 135:145] = 0
        self.assertEqual(scan(frame, (910, 302)), ([0., 288.5], None))
        frame[235:385, 186:229] = 0
        self.assertIsNone(scan(frame, (281, 312))[1])
        frame[235:385, 341:385] = 0
        fit, track = scan(frame, (281, 312))
        self.assertIsNone(fit)
        self.assertEqual(track[:4], [285., 309.5, 0., 199.])
        self.assertEqual(scan(frame, None), (None, track))
        self.assertEqual(scan(frame, (884, 302)), (None, None))

    def test_slanted_track(self):
        frame = np.full((720, 1280, 3), 200, dtype=np.uint8)
        for y in range(235, 385):
            dx = round((y-310)*-.1)
            frame[y, 187+dx:232+dx] = 0
            frame[y, 332+dx:378+dx] = 0
        _, track = scan(frame, (280, 314))
        self.assertAlmostEqual(track[2], -5.71, delta=.2)

    def test_signed_offsets_require_independent_measurements(self):
        ink = [[i, i, [-.1, 285.], None] for i in range(5)]
        robot = [[10+i, i, None, [255, y], None] for i, y in enumerate((340, 360, 380))]
        self.assertIsNone(offsets(ink+robot[:2]))
        self.assertIsNone(offsets(ink[:4]+robot))
        self.assertEqual(offsets(ink+robot)["median_px"], -30.)
        self.assertEqual(offsets(ink+robot)["max_abs_px"], 32.)

    def test_orange_edge(self):
        frame = np.full((720, 1280, 3), 200, dtype=np.uint8)
        self.assertIsNone(orange_heading(frame, (560, 67)))
        frame[60:141, 496:654] = 0
        self.assertEqual(orange_heading(frame, (560, 67)), [560, 140., 0.])
