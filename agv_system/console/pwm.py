"""Observe the 2B double's command/return boundary through public cycle data."""
from agv_system.edge.motor import manual_pwm


def motion_context(status):
    return status.boot_id, status.run_id, status.mission_id, status.drive_epoch


def sample_context(status):
    return motion_context(status), status.connection_id, status.state_rev


class PwmTelemetry:
    def __init__(self):
        self.previous = None
        self.sample = None
        self.outer = 0.
        self.manual_ms = None

    def observe(self, cycle):
        status = cycle.result.status
        if self.sample and self.sample[0] != sample_context(status):
            self.sample = None
        outer, manual_ms = self.outer, self.manual_ms
        for output in cycle.outputs:
            permit = output.permit
            requested = None
            if output.reason == "apply" and permit and permit == cycle.result.permit:
                if permit.state == "MANUAL_ACTIVE":
                    # Match 2B's acceleration inputs before consuming this return.
                    elapsed = 50 if manual_ms is None else permit.issued_ms - manual_ms
                    requested = manual_pwm(permit, outer, elapsed)
                elif (permit.state == "AUTO_ACTIVE" and cycle.observation and cycle.steering
                      and cycle.observation.frame_id == permit.frame_id):
                    requested = cycle.steering.pwm
            if output.epoch == status.drive_epoch:
                self.sample = sample_context(status), output, requested
            if permit and permit.state == "MANUAL_ACTIVE":
                self.outer, self.manual_ms = max(map(abs, output.pwm)), output.ms
            elif output.pwm == (0., 0.):
                self.outer, self.manual_ms = 0., None
        if (not self.previous or motion_context(status) != motion_context(self.previous)
                or (status.state == "BLOCKED") != (self.previous.state == "BLOCKED")):
            self.outer, self.manual_ms = 0., None
        self.previous = status

    def fields(self, status, now):
        if not self.sample or self.sample[0] != sample_context(status):
            return {}
        _, output, requested = self.sample
        remaining = output.until_ms - now if output.until_ms is not None else 700
        if remaining <= 0:
            return {}
        return dict(requested_pwm=requested, returned_pwm=output.pwm,
                    pwm_state_rev=status.state_rev, pwm_drive_epoch=output.epoch,
                    pwm_valid_for_ms=remaining, pwm_sample_ms=output.ms)
