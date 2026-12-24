import unittest
import numpy as np, cv2
from agv_system.phase12 import closure as c
from agv_system.phase12.floor import MASK
def sample(fork=True):
    img = np.full((*MASK.shape,3),195,np.uint8)
    if fork:
        cv2.rectangle(img,(44,14),(116,58),(12,135,208),-1)
        cv2.line(img,(82,70),(150,21),(40,40,40),6)
    cv2.line(img,(82,128),(82,0),(40,40,40),6)
    return img

def moved(a,offset=(7,-8),degrees=-14):
    r = c.rotate(np.deg2rad(degrees))
    return cv2.warpAffine(a,np.column_stack([r,c.CENTER-r@c.CENTER+offset]),MASK.shape[::-1],
                          flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR,borderValue=(195,195,195))


class ClosureTest(unittest.TestCase):
    def test_noncoincident_start_after_pivot(self):
        a = sample()
        result = c.register((a,MASK),(moved(a,(17,-40),-2),MASK))
        self.assertEqual(result["status"],"closed")
        self.assertEqual(result["offset"],[17,-40])
        self.assertEqual(result["degrees"],-2)
        result = c.register((a,MASK),(moved(a,(0,-60),-2),MASK))
        self.assertNotEqual(result["status"],"closed")

    def test_offset_not_forced_to_origin(self):
        a = sample()
        result = c.register((a,MASK),(moved(a),MASK))
        self.assertEqual(result["status"],"closed")
        self.assertEqual(result["offset"],[7,-8])
        self.assertEqual(result["degrees"],-14)
        self.assertGreater(result["margin"],.035)

    def test_reject_repetitive_weak_and_different(self):
        a = sample(False)
        for other in (a,sample(),np.full_like(a,179)):
            self.assertNotEqual(c.register((a,MASK),(other,MASK))["status"],"closed")
        b = sample()
        b[b[:,:,2]>200] = (208,94,12)
        self.assertEqual(c.register((sample(),MASK),(b,MASK))["status"],"color_mismatch")

    def test_both_winding_signs_and_wrong_direction(self):
        a = sample()
        for direction,other,sign in (("cw","ccw",1),("ccw","cw",-1)):
            # Stationary bursts have identical observations at both endpoints.
            t = np.pad(np.linspace(0,2*np.pi,221),7,mode="edge")
            poses = np.stack([600+sign*160*(1-np.cos(t))+t*6,600-160*np.sin(t)],axis=1)
            steps = [(i,i/10.,p,float(sign*.92*t[i]),a) for i,p in enumerate(poses)]
            colors = set("abcd")
            info,result = c.solve(steps,MASK,340,direction,colors)
            self.assertEqual(info["status"],"closed")
            np.testing.assert_allclose(result[0], [600,600,0])
            np.testing.assert_allclose(result[-1], [600,600,sign*2*np.pi])
            self.assertIsNone(c.solve(steps,MASK,340,other,colors)[1])
            self.assertIsNone(c.solve(steps[:120],MASK,340,direction,colors)[1])

    def test_gap_preserves_tile(self):
        from .floor import Floor
        f = Floor()
        jpeg = cv2.imencode(".jpg",np.full((224,224,3),180,np.uint8))[1].tobytes()
        for i in (1,2,31):
            f.add(i,i*.1,0.,0.,jpeg)
        result = f.finish("cw")
        self.assertEqual(result["after"]["loop"]["status"],"gap")
        self.assertEqual(result["before"]["texture"],result["after"]["texture"])
        self.assertFalse(result["before"]["camera"])
        self.assertFalse(f.samples)
        self.assertFalse(f.add(32,3.2,0.,0.,jpeg))
        self.assertIsNone(f.finish("cw"))
