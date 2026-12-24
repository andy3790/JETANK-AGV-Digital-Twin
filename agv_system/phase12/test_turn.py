"""Kinematic fixture. No robot, container or camera is opened."""
import unittest

from .session import Mission
from .turn import Turn, PWM, SLOW, checked_turn, specification, estimate_seconds, rotation, observe
from .course import plan
from .approach import Output
from .floor import np, cv2, ground


def movie(sign, target):
    """Render the same textured ground at known rotations through the actual lens."""
    x,y = np.meshgrid(np.arange(224),np.arange(224))
    q = ground(np.c_[x.ravel(),y.ravel()].astype(float))
    carpet = np.random.RandomState(3).randint(0,255,(1024,1024),dtype=np.uint8)
    carpet = cv2.GaussianBlur(carpet,(7,7),1.4)
    angle = 0.
    for i in range(280):
        if i>=3:
            angle += 1.5 if angle<target-16 else .75
            angle = min(angle,target)
        a = np.radians(sign*angle)
        mat = np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
        uv = (q@mat*1210+512).astype('f').reshape(224,224,2)
        gray = cv2.remap(carpet,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        yield cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR),1+i*.05,i


class TurnTests(unittest.TestCase):
    def test_limits(self):
        for n in (True,None,0,14,181,180.,float("nan")):
            with self.assertRaises(ValueError):
                specification("LEFT",n)
        for obj in (dict(side="LEFT",degrees=90),dict(mode="pivot",degrees=90,side="LEFT",goal="home"),
                    dict(mode="pivot",degrees=90,side="FORWARD")):
            with self.assertRaises(ValueError):
                checked_turn(obj)
        self.assertLess(estimate_seconds(90),estimate_seconds(180))

    def test_road_envelope_is_separate(self):
        road = Output(.75)
        for left,right in ((.75,-.18),(-.18,.75),(-.126,.28)):
            self.assertEqual(road.apply(left,right,.75),(left,right))
        for left,right in ((.75,-.181),(-.127,.28),(.44,-.44),(-.44,.44)):
            with self.assertRaises(ValueError):
                road.apply(left,right,.75)

    def test_session_and_cancellation(self):
        def send(m,op,spec):
            s = m.report(.2)
            m.command(dict(session=m.session,owner="x"*32,seq=s["seq"],token=s["token"],
                           op=op,spec=spec,cruise=PWM),.2)
        spec = specification("LEFT",180)
        with self.assertRaises(ValueError):
            Mission("a",0,False,pivot_only=True)
        with self.assertRaises(ValueError):
            send(Mission("a",0,True),"reserve",spec)
        m = Mission("a",0,True,pivot_only=True)
        with self.assertRaises(ValueError):
            send(m,"reserve",plan("home"))
        send(m,"reserve",spec)
        self.assertEqual(m.phase,"reserved")
        send(m,"start",specification("RIGHT",180))
        self.assertEqual(m.phase,"stopped")
        for op in ("stop","timeout"):
            m = Mission("b",0,True,pivot_only=True)
            send(m,"reserve",spec)
            send(m,"start",spec)
            self.assertEqual(m.phase,"driving")
            if op=="stop":
                send(m,"stop",spec)
            else:
                m.tick(1.5)
            self.assertEqual(m.phase,"stopping")
            m.returned(1.6,True,"finish")
            self.assertEqual(m.phase,"stopped")

    def test_stale_reverse_stalled_and_jump_latch(self):
        for stamp,value,seq in ((.31,1,4),(.15,-3,4),(.15,8,4),(.15,1,5),(.15,float("nan"),4)):
            t = Turn(specification("RIGHT",90))
            self.assertEqual(t.update(3,.1,0,.11),(PWM,-PWM))
            self.assertIsNone(t.update(seq,stamp,value,stamp+.01))
            self.assertIsNone(t.update(4,.16,1,.17))
        t = Turn(specification("RIGHT",90))
        for i in range(18):
            t.update(i+3,i*.05,0,i*.05+.01)
        self.assertEqual(t.reason,"turn_stalled")

    def test_low_contrast(self):
        blank = np.full((224,224),145,'uint8')
        self.assertIsNone(rotation(blank,blank))

    def test_stripe_without_corners_and_eta(self):
        from .turn import stripe_rotation
        y,x = np.indices((224,224))
        q = ground(np.c_[x.ravel(),y.ravel()].astype(float))
        def paint(heading):
            angle = np.degrees(np.arctan2(q[:,0],-q[:,1]))+heading
            return np.where(abs(angle-6)<3,30,170).astype("uint8").reshape(224,224)
        for side in (-1,1):
            self.assertAlmostEqual(stripe_rotation(paint(0),paint(side*2)),side*2,delta=.2)
            self.assertAlmostEqual(stripe_rotation(paint(0),paint(side*2),True),side*2,delta=.2)
        self.assertAlmostEqual(estimate_seconds(180,"LEFT",True),10.59)
        self.assertAlmostEqual(estimate_seconds(180,"RIGHT",True),10.97)

    def test_observation_loss_does_not_repeat_last_command(self):
        seq = movie(1,90)
        class Gap:
            def read(self):
                frame,stamp,i = next(seq)
                if i==8:
                    frame.fill(120)
                self.clock = stamp+.01
                return frame, stamp, i
            def exists(self):
                return False
        cam = Gap()
        issued = []
        def capture(mode,stamp,angle,i,flush):
            issued.append(i)
        observe(cam,cam,specification("RIGHT",90),lambda:cam.clock,capture,None)
        self.assertEqual(issued,list(range(3,9)))

    def test_maximum_turn_time(self):
        t = Turn(specification("RIGHT",180))
        for i in range(255):
            t.update(i+3,i*.05,i*.25,i*.05+.01)
        self.assertEqual(t.reason,"gate")
        self.assertLessEqual(t.count,240)

    def test_continuous_commands(self):
        for direction,sign in (("RIGHT",1),("LEFT",-1)):
            for target in (15,45,90,180):
                t = Turn(specification(direction,target))
                a = 0.
                for i in range(240):
                    pair = t.update(i+3,i*.05,a*sign,i*.05+.012)
                    if pair is None:
                        break
                    self.assertEqual(pair[0],-pair[1])
                    self.assertIn(pair[0]*sign,(SLOW,PWM))
                    a += .75 if t.braking else 1.5
                self.assertEqual(t.reason,"finish")
                self.assertLessEqual(abs(a-target),1.5)
                self.assertTrue(t.braking)
                self.assertIsNone(t.update(i+4,13.,0.,13.))

    def test_optical_half_turn(self):
        for direction,sign in (("LEFT",-1),("RIGHT",1)):
            seq = movie(sign,180)
            t = Turn(specification(direction,180))
            class Fake:
                confirmed = False
                def read(self):
                    row = next(seq)
                    self.clock = row[1]+.01
                    return row
                def exists(self):
                    return bool(t.reason)
                def read_text(self):
                    return t.reason
            cam = Fake()
            def emit(mode,stamp,total,i,flush):
                self.assertEqual(mode,"PIVOT")
                t.update(i,stamp,total,cam.clock)
            def stable(cam,done,pts,confirm):
                cam.confirmed = all(confirm(cam.read()[0]) for _ in range(10))
            observe(cam,cam,specification(direction,180),lambda:cam.clock,emit,stable)
            self.assertEqual(t.reason,"finish",(t.index,t.angle))
            self.assertTrue(cam.confirmed)
            self.assertTrue(6.<t.last-t.first<7.5)
