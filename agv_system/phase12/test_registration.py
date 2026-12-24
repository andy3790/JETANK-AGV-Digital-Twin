"""No motors, sockets or camera access."""
import unittest
from unittest.mock import patch

import numpy as np

from . import floor, registration
from .test_closure import sample, moved


class RegistrationTest(unittest.TestCase):
    def test_measured_turns_improve_the_prediction_in_both_directions(self):
        a = sample()
        old = registration.prepare(a,floor.MASK)
        for degrees in (-4,0,3):
            with self.subTest(degrees=degrees):
                b = moved(a,(.7,-4),degrees)
                new = registration.prepare(b,floor.MASK)
                pose,before,after = registration.refine(old,new,(0.,-3.,np.deg2rad(degrees-1.6)))
                np.testing.assert_allclose(pose[:2],[.7,-4],atol=.15)
                self.assertLess(abs(np.rad2deg(pose[2])-degrees),.15)
                self.assertLess(after,.25*before)

    def test_no_alignment_for_blank_no_overlap_or_no_improvement(self):
        old = registration.prepare(sample(),floor.MASK)
        flat = registration.prepare(np.full_like(sample(),145),floor.MASK)
        self.assertIsNone(registration.refine(old,flat,(0,0,0)))
        self.assertIsNone(registration.refine(old,old,(0,0,0)))
        self.assertIsNone(registration.refine(old,old,(0,-145,0)))

    def test_gap_and_stopped_frames_do_not_nudge_position(self):
        f = floor.Floor()
        img = np.full((224,224,3),150,np.uint8)
        jpeg = floor.cv2.imencode(".jpg",img)[1].tobytes()
        with patch.object(registration,"refine",return_value=None) as refine:
            for item in [(1,0.),(2,.1),(3,.2),(4,.6),(5,2.)]:
                seq,t = item
                self.assertTrue(f.add(seq,t,max(0,seq-2)*.04,0.,jpeg))
            self.assertEqual(refine.call_count,1)
            self.assertEqual(f.lost,1)
            self.assertEqual(f.aligned,0)
            self.assertEqual(f.scene()["residual"],[0.,0.])

    def test_better_source_replaces_poor_coverage(self):
        tile = floor.Floor()
        patch1 = np.full_like(sample(),125)
        patch2 = np.full_like(sample(),160)
        tile.paint(patch1,1)
        tile.paint(patch2,2)
        self.assertTrue(np.all(tile.grid[tile.observed!=0]>=124))
        self.assertEqual(tile.quality.shape,tile.observed.shape)
