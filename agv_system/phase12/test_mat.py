import unittest
from .session import Mission
from .course import plan, STOPS
from .mat import STATIONS, DOTS, ROADS, estimate, edges, valid_pose


class TestPanel(unittest.TestCase):
    def packet(self, m, op, speed):
        return dict(session=m.session, owner='1'*32, token=m.token, seq=m.report(.1)['seq'],
                    op=op, spec=plan('home'), cruise=speed)

    def test_bounds_fixed_and_ceiling(self):
        for bad in (.39, 1.01, True, None, '0.5', .555, float('nan'), .91):
            m = Mission('s', 0., True, ceiling=.90)
            m.command(self.packet(m, 'reserve', bad), .1)
            self.assertEqual(m.phase, 'ready')
        m = Mission('s', 0., True, fixed=True)
        m.command(self.packet(m, 'reserve', .76), .1)
        self.assertEqual(m.phase, 'ready')

    def test_reservation_speed(self):
        for value in (.4, .75, .91, 1.):
            for op in ('same', 'different', 'missing'):
                m = Mission('s', 0., True)
                m.command(self.packet(m, 'reserve', value), .1)
                self.assertEqual(m.phase, 'reserved')
                p = self.packet(m, 'start', value if op == 'same' else .89)
                if op == 'missing':
                    del p['cruise']
                m.command(p, .2)
                self.assertEqual(m.phase, 'driving' if op == 'same' else 'stopped')
                self.assertEqual(m.cruise, value)

    def test_pose_ttl_and_isolation(self):
        m = Mission('s', 0., True)
        m.phase = 'driving'
        m.pose_stamp = 1.
        m.pose = estimate(plan('home'), 1, 5., .10)
        m.position(1., 1., 1, (10, 20))
        self.assertIsNone(m.point)
        self.assertEqual(m.report(1.6)['pose']['xyh'][:2], list(DOTS['orange']))
        for t in (.9, 1.66):
            self.assertIsNone(m.report(t)['pose'])
        m.phase = 'arrived'
        self.assertIsNone(m.report(1.1)['pose'])

    def test_all_stops(self):
        for goal in STOPS:
            spec = plan(goal)
            self.assertTrue(set(edges(spec)) <= ROADS.keys())
            p = estimate(spec, 0, STATIONS[goal], STATIONS[goal])
            self.assertTrue(valid_pose(p))
            self.assertEqual(p['xyh'][:2], list(DOTS[goal]))
            self.assertIsNone(estimate(spec, 0, STATIONS[goal]+1.3, 0))
        self.assertIsNone(estimate(plan('home'), 6, 10., 1.))
        self.assertIsNone(estimate(plan('home'), 1, float('nan'), 1.))
        self.assertFalse(valid_pose(dict(xyh=[True, 0, 1], segment='green-inner', source='pwm')))
