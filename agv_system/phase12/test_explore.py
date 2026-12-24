import unittest
from .course import STOPS,checked,plan
from .approach import FrontTrip
from .session import Mission
from .wire import HEADER,unpack


class ExploreTests(unittest.TestCase):
    def test_routes(self):
        for goal in STOPS:
            route=plan(goal,direction='cw')
            self.assertEqual(checked(route),route)
            self.assertEqual(route['red']=='LEFT',goal=='outer')
            self.assertEqual(route['green']=='RIGHT',goal=='inner')
            with self.assertRaises(ValueError):
                checked(dict(route,direction="ccw"))
        route=plan("home",blocked={"start-red","purple-green"},direction="cw")
        self.assertEqual(checked(route)["path"],
                         ["start","outer","red","blue","purple","inner","green","orange","home"])
        with self.assertRaises(ValueError):
            plan("home",blocked={"start-red","start-outer"},direction="cw")
        with self.assertRaises(ValueError):
            plan("home","LEFT","RIGHT",direction="cw")

    def test_direction_lock(self):
        m=Mission("test",0.,True)
        spec=plan("home",direction="cw")
        packet=dict(spec=spec,session=m.session,op="reserve",seq=m.report(.1)["seq"],owner="x"*32)
        m.command(packet,.1)
        self.assertEqual(m.phase,"reserved")
        m.command(dict(packet,op="start",spec=plan("home"),token=m.token),.2)
        self.assertEqual(m.phase,"stopped")

    def test_clockwise_markers(self):
        def observe(trip, red=True):
            t=0.
            for key,ticks,arm in [("red",55,"red" if red else "-"),("blue",80,"-"),
                                  ("green",60,"green"),("orange",50,"-"),("yellow",51,"-")]:
                for i in range(ticks+(63 if key=="yellow" else 29)):
                    t+=.05
                    result=trip.observe(t,key if i<ticks else "-",arm if i<4 else "-")
                    if result!="seen":
                        return result
                    trip.applied((trip.limit,trip.limit))
        for key in STOPS:
            trip=FrontTrip(key,.75,clockwise=True)
            self.assertEqual(observe(trip),"finish",key)
        self.assertEqual(observe(FrontTrip("home",.75,clockwise=True),False),"wrong_branch")

    def test_session_wire(self):
        data=HEADER.pack(b'JTF2',b'a'*32,1,2.,.1,.4)+b'img'
        self.assertEqual(unpack(data,"a"*32)[-1],b"img")
        for bad in (data[:-3],data+b'X'*24000,b"",data.replace(b'JTF2',b'JF01')):
            with self.assertRaises(ValueError):
                unpack(bad,"a"*32)
        with self.assertRaises(ValueError):
            unpack(data,"b"*32)

    def test_overlap_keeps_distinct_repeated_colours(self):
        from .floor import distinct
        def zone(x,width,key,hits):
            return dict(key=key,hits=hits,center=[x+width/2,width/2],
                        polygon=[[x,0],[x+width,0],[x+width,width],[x,width]])
        a=zone(.1,.2,"orange",40)
        b=zone(.15,.10,"red",9)
        c=zone(.6,.2,"orange",24)
        d=zone(.65,.1,"red",22)
        self.assertEqual(distinct([b,a,c,d]),[a,c,d])

    def test_no_footprints_without_evidence(self):
        import numpy as np
        import cv2
        from .floor import Floor
        data=Floor()
        self.assertIsNone(data.scene())
        def jpeg(bgr):
            img=np.full((224,224,3),180,np.uint8)
            img[60:155,65:170]=bgr
            return cv2.imencode('.jpg',img)[1].tobytes()
        blank=jpeg([180,180,180])
        self.assertTrue(data.add(1,1.,0.,0.,blank))
        self.assertFalse(data.scene()["zones"])
        self.assertFalse(data.add(1,1.,0.,0.,blank))
        for i in range(2,6):
            data.add(i,1+i*.1,0.,0.,jpeg([42,50,195]))
        self.assertEqual([z["key"] for z in data.scene()["zones"]],["red"])
        self.assertTrue(data.add(6,3.,0.,0.,blank))
        self.assertEqual(data.scene()["lost"],1)
        self.assertFalse(data.scene()["zones"])
