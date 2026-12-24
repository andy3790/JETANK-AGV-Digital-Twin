"""Original-mat visual steering for a known travel direction, with forward-only PWM."""
import math
import numpy as np
from junction_control import Servo
from junction_stripe import StripeObserver
from road_control import FieldController, MAX_AGE, ROWS


class JunctionPolicy:
    def __init__(self, folder, direction):
        if direction not in ('forward', 'reverse'):
            raise ValueError('Select an original-mat travel direction')
        self.direction = direction
        self.servo = Servo(folder / 'junction_servo.npz')
        self.observer = StripeObserver()
        self.reset()
    def reset(self):
        self.choice = None
        self.active_since = None
        self.last_sample = None
        self.lateral_rate = 0.0
        self.exit_until = None
        self.outer_edge_until = None
    def prepare(self, rgb, points, scores, road, now):
        grid = rgb.reshape(28, 8, 28, 8, 3).mean((1, 3), dtype=np.float32)
        turn, p = self.servo.predict_grid(grid, self.direction)
        xy, v, rd, stats = self.observer.observe(rgb, grid, p, points, scores, road, now, self.direction)
        valid = np.flatnonzero(v >= 0.6)
        optic = None
        if len(valid) > 1 and valid[0] == 0:
            i = valid[-1]
            slope = (xy[0, 0] - xy[i, 0]) / (ROWS[0] - ROWS[i])
            optic = float(np.clip(0.65 * (112.0 - xy[0, 0]) / 112.0 + 1.2 * slope, -1.0, 1.0))
        mismatch = abs(float(points[0, 0] - xy[0, 0])) > 15.0 or scores[0] < 0.6 or road < 0.6
        if optic is not None and mismatch:
            turn = 0.76 * turn + 0.24 * optic
        if len(valid) == 1 and valid[0] == 0 and (scores[0] < 0.6 or road < 0.6):
            # When the normal gate loses a visibly bounded stripe, its local tangent
            # still points toward the visible exit. Only creep while it is confirmed.
            row = stats['rows'][0]
            if row and row['confirmed'] and (abs(xy[0, 0] - 112.0) > 25.0):
                toward = float(np.sign(112.0 - xy[0, 0]))
                if toward * turn < 0.55:
                    turn = 0.55 * toward
        if 0 in valid:
            x = float(xy[0, 0])
            if self.last_sample is not None:
                old, t = self.last_sample
                dt = now - t
                if 0.012 < dt < 0.16:
                    rate = np.clip((x - old) / dt, -470.0, 470.0)
                    self.lateral_rate += min(1.0, dt / 0.105) * (rate - self.lateral_rate)
            self.last_sample = (x, now)
        sign = 1.0 if self.direction == 'forward' else -1.0
        bend = sign * (xy[0, 0] - xy[1, 0]) / 60.0 if 0 in valid and 1 in valid else 0.0
        lateral_approach = sign * self.lateral_rate < -40.0
        near = float(xy[0, 0])
        if stats['fork_memory'] and near > 175 and (0 in valid) and (1 in valid) and (abs(near - xy[1, 0]) < 21.0):
            self.outer_edge_until = now + 1.55
        followed_edge = self.outer_edge_until is not None and now < self.outer_edge_until
        far_bend = sign * (xy[1, 0] - xy[2, 0]) / 60.0 if 2 in valid and 1 in valid else 0.0
        converging = bend > 0.17 and far_bend > 0.36
        if followed_edge and (converging or (bend > 0.29 and (lateral_approach or bend > 0.49))):
            self.exit_until = now + 0.3
        exit_turn = self.exit_until is not None and now < self.exit_until
        if exit_turn:
            turn = sign * max(sign * turn, min(0.95, 0.42 + 0.53 * max(0.0, bend)))
        stats.update(exit_turn=bool(exit_turn),near_rate=float(self.lateral_rate),turn=float(turn),optical_turn=optic,disagreement=bool(mismatch),
                     used_points=xy.tolist(),used_confidence=v.tolist(),used_road=float(rd))
        self.turn = float(np.clip(turn, -1.0, 1.0))
        self.stats = stats
        stats['incoming_s_probability'] = self.servo.branch_probability
        return (xy, v, rd, stats)

    def select(self, points, valid, speed, now):
        if self.active_since is None:
            self.active_since = now
        warm = min(1.0, max(0.0, (now - self.active_since - 0.72) / 1.7))
        low = 0.76 + warm * 0.105
        high = 0.94 + warm * 0.035
        incoming = self.stats['incoming_s_probability']
        projection = np.clip(self.lateral_rate * (0.16 if incoming > 0.45 else 0.045), -45.0, 45.0)
        edge = (112.0 - float(points[0, 0]) - projection) / 112.0
        guard = float(np.clip((abs(edge) - low) / (high - low), 0.0, 1.0))
        # The camera is forward of the body. A stripe already moving back toward
        # image centre need not pull the chassis into the interior of the bend.
        if edge * self.lateral_rate > 10.0 and abs(edge) < 0.92:
            guard *= 0.45
        turn = self.turn
        if guard > 0 and (not self.stats['exit_turn']):
            turn = float(np.sign(edge)) * max(float(np.sign(edge)) * turn, guard)
        fraction = abs(turn)
        # Slider is an upper bound. Approach a fork or a near-only exit at low forward PWM.
        ambiguous = self.stats['disagreement'] or any((r and r['bands'] > 1 for r in self.stats['rows']))
        limit = min(speed, 0.45 - 0.12 * fraction, 0.33 if ambiguous else 0.45, 0.31 if not any(valid[1:]) else 0.45)
        if self.stats['exit_turn'] or abs(self.lateral_rate) > 145.0:
            limit = min(limit, 0.235)
        floor = min(0.1, limit)
        fast = min(speed * (1.0 + 1.0 / 3.0), floor + (limit - floor) * (1.0 + fraction))
        slow = floor + (fast - floor) * (1.0 - fraction) / (1.0 + fraction) if fraction < 0.995 else 0.0
        pair = (slow, fast) if turn >= 0 else (fast, slow)
        self.choice=dict(action="yellow_outer",normalized_turn=turn,yaw_rate_rps=.8*turn,
            direction=self.direction,preview_pwm_limit=limit,junction=self.stats)
        return (pair, '외곽선 추종')


def make_junction(folder, direction):
    control = FieldController('smooth')
    control.mode = 'junction'
    control.policy = JunctionPolicy(folder, direction)
    # This policy supplies the curve and visibility speed cap; reuse the field
    # controller's age, reacquisition, operator cap and paired PWM slew logic.
    control.settings = dict(control.settings, sharp_curve_scale=1.0, near_only_scale=1.0)
    control.junction_stats = None
    control.stop('startup')
    return control


def junction_step(control, bgr, points, scores, road, speed, now, captured):
    policy = control.policy
    if not 0 <= now - captured < MAX_AGE or not 0 < speed <= 1 or (not math.isfinite(speed)):
        policy.observer.reset()
        control.junction_stats = None
        return control.step(points, scores, road, speed, now, captured)
    if (bgr is None or bgr.shape!=(224,224,3) or bgr.dtype!=np.uint8 or points.shape!=(3,2)
        or scores.shape!=(3,) or not np.isfinite(points).all() or not np.isfinite(scores).all()
        or not math.isfinite(road) or np.any(abs(points[:,1]-ROWS)>.01)
        or np.any(points[:,0]<0.) or np.any(points[:,0]>=224.)):
        policy.observer.reset()
        control.junction_stats = None
        control.stop('invalid_waypoints')
        return (None, '유효한 RGB와 목표점 대기')
    xy, v, rd, stats = policy.prepare(bgr[:, :, ::-1], points, scores, road, now)
    control.junction_stats = stats
    return control.step(xy, v, rd, speed, now, captured)
