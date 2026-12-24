from dataclasses import replace
from types import SimpleNamespace
import unittest

from agv_system.control import Permit, State
from agv_system.edge import Cycle, Output

from .pwm import PwmTelemetry


class PwmSamples(unittest.TestCase):
    def test_manual_requests_and_returns_share_a_sample(self):
        p = Permit(boot_id="b", run_id="run", mission_id=None, drive_epoch=2,
                   state=State.MANUAL_ACTIVE, max_pwm=.35, issued_ms=100, expires_ms=250,
                   seq=1, throttle=.5, steering=0.)
        s = SimpleNamespace(boot_id="b", connection_id="c", run_id="run", mission_id=None,
                            drive_epoch=2, state=State.MANUAL_ACTIVE, state_rev=7)
        telemetry = PwmTelemetry()

        def observe(status, permit, ms, returned, reason="apply"):
            output = Output(ms, reason, returned, status.drive_epoch, permit,
                            permit.expires_ms if permit else None)
            telemetry.observe(Cycle(ms, SimpleNamespace(status=status, permit=permit), (output,)))
            return telemetry.fields(status, ms)

        # Seed the previous cycle as 2B does before moving.
        ready = SimpleNamespace(**(vars(s) | {"state": State.MANUAL_READY, "state_rev": 6}))
        telemetry.observe(Cycle(90, SimpleNamespace(status=ready, permit=None), ()))
        first = observe(s, p, 100, (.12, .11))
        self.assertEqual(first["requested_pwm"], (.13, .13))
        self.assertEqual(first["returned_pwm"], (.12, .11))
        self.assertEqual(first["pwm_sample_ms"], 100)

        # Acceleration uses the previous return and the actual application time.
        left = replace(p, seq=2, steering=.55, issued_ms=110, expires_ms=260)
        sample = observe(s, left, 112, (.05, .14))
        self.assertAlmostEqual(sample["requested_pwm"][0], .146 * .45)
        self.assertAlmostEqual(sample["requested_pwm"][1], .146)
        self.assertEqual(sample["returned_pwm"], (.05, .14))
        right = replace(p, seq=3, steering=-.55, issued_ms=162, expires_ms=312)
        sample = observe(s, right, 163, (.17, .07))
        self.assertEqual(sample["requested_pwm"], (.175, .175 * (1 - .55)))
        self.assertEqual(telemetry.fields(s, 312), {})

        stopped = SimpleNamespace(**(vars(s) | {"drive_epoch": 3, "state_rev": 8,
                                                "state": State.STOPPING}))
        self.assertEqual(telemetry.fields(stopped, 164), {})
        zero = observe(stopped, None, 164, (0., 0.), "stop")
        self.assertIsNone(zero["requested_pwm"])
        self.assertEqual(zero["returned_pwm"], (0., 0.))
        auto = SimpleNamespace(**(vars(stopped) | {"state_rev": 9, "state": State.AUTO_READY}))
        telemetry.observe(Cycle(167, SimpleNamespace(status=auto, permit=None), ()))
        self.assertEqual(telemetry.fields(auto, 167), {})
