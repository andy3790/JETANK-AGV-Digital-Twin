"""RGB and ego-motion control for the collision lab, with no scene or hardware input."""
import math
import numpy as np

from drive_model import velocity_commands, motor_target
from jetank_ml.common import candidate_names
from jetank_ml.controller import stop
from jetank_ml.motion import validate


def ground_points(pixels, model, camera):
    """Convert visible pixel centres to points in the local chassis frame."""
    from camera_effects import inverse_coordinates
    pitch = math.radians(camera["pitch_down_deg"])
    c, s = math.cos(pitch), math.sin(pitch)
    u, v = (np.asarray(pixels, dtype=float)+.5).T
    x, y = inverse_coordinates(u, v, model)
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = camera["height_m"]/(s+y*c)
        forward = camera["forward_offset_m"]+depth*(c-y*s)
        lateral = camera["lateral_offset_m"]-depth*x
    return forward, lateral, depth


def lane_offset(path, model, camera):
    if not path:
        return 0.
    x, y, depth = ground_points(path, model, camera)
    near = y[(depth > 0) & (x >= .20) & (x <= .34) & np.isfinite(y)]
    return float(np.clip(np.median(near), -.07, .07)) if len(near) >= 3 else 0.


def visible_obstacle(blobs, model, camera):
    """Project the feet of upright silhouettes onto the assumed plane of the mat."""
    best = None
    for left, right, bottom in blobs:
        forward, lateral, depth = ground_points([(left,bottom), (right,bottom)], model, camera)
        if not np.isfinite(forward).all() or min(depth) < 0:
            continue
        dist, offset = float(forward.mean()), float(lateral.mean())
        radius = float(np.ptp(lateral)/2)
        if .23 < dist < .57 and .009 < radius < .095 and abs(offset)-radius < .175:
            if best is None or dist < best[0]:
                best = (dist, offset, radius)
    return best


class RoadPolicy:
    """MatDrive steering with collision-gated arcs and a bounded one-obstacle bypass."""
    def __init__(self, spec, drive, speed, mode, model, camera):
        self.spec, self.drive, self.speed = spec, drive, speed
        self.mode, self.model, self.camera = mode, model, camera
        self.phase = "follow"
        self.clock = self.elapsed = self.missing = self.reacquired = 0.
        self.x = self.y = self.yaw = 0.
        self.target = None
        self.previous = None
        self.side = 0
        self.lane = 0.
        self.edge = 0
        self.edge_time = -math.inf
        self.turn = 0
        self.events = []
        self.failed = self.lost = False
        self.retreated = False
        self.tau = drive["time_constant_s"]

    @property
    def maneuver(self):
        return self.phase not in ("follow", "resumed")

    def enter(self, phase):
        self.phase = phase
        self.elapsed = 0.
        self.events.append(dict(phase=phase, time_s=round(self.clock, 3)))

    def advance(self, initial, final, dt):
        v, w = (np.array(initial)+final)*.5
        self.clock += dt
        self.elapsed += dt
        self.x += dt*v*math.cos(self.yaw+w*dt/2)
        self.y += dt*v*math.sin(self.yaw+w*dt/2)
        self.yaw += dt*w

    def detect(self, road):
        if self.mode in ("stop","road_only") or self.phase != "follow" or self.target:
            return
        blob = visible_obstacle(road["silhouettes"],self.model,self.camera)
        prior, self.previous = self.previous, blob
        if not blob or not prior or math.dist(blob[:2],prior[:2]) > .045:
            return
        dist, side, radius = blob
        # Anchor the maneuver in the current camera direction, even if this
        # obstacle first becomes visible after a bend.
        self.x, self.y, self.yaw = 0., 0., 0.
        self.target = (dist, side, radius)
        self.lane = lane_offset(road.get("path"), self.model, self.camera)
        self.side = -1 if side > self.lane else 1
        # The visible foot can be much narrower than a rounded obstacle.
        # Leave room for the rear corner swinging out in the next curve.
        body = self.spec["robot"]
        edge = body["width_m"]/2 + max(radius, .047) + self.side*side
        needed = edge + .052
        # When the whole observed foot is to one side, limit the extra
        # outward swing to retain the road in view during countersteering.
        # Keep the larger margin for silhouettes crossing the centre ray.
        if abs(side) > radius:
            needed = min(needed, max(.14, edge + body["clearance_margin_m"]))
        self.offset = float(np.clip(needed, .032, min(.192, .147+self.side*self.lane)))

    def contact(self):
        # Only a binary contact event reaches this state machine. Never pass pose
        # or the simulated obstacle location. A second impact always ends the test.
        if (self.mode != "recover" or self.phase != "follow" or not self.target
                or self.x < .14 or abs(self.yaw) > .38 or abs(self.y) > .035):
            return False
        self.retreat_end = max(.012, self.x-.24)
        self.enter("brake")
        return True

    def _edge(self, road):
        # Use both ends of the visible route. A bend moving across the
        # bottom of the image needs an earlier response than a straight line.
        path = road.get("path")
        if not road["pwm"] or not path:
            return
        near, far = 112-path[0][0], 112-path[-1][0]
        direction = 1 if far > 0 else -1
        if (direction*near > 72 and abs(far) > 40) or (direction*near > -18 and abs(far) > 58):
            self.edge, self.edge_time = direction, self.clock

    def _merge(self, road, projected_yaw):
        self._edge(road)
        gap = self.target[0]-self.x
        edge = self.edge if self.clock-self.edge_time < 1.25 else 0
        if edge == self.side and gap < .165:
            # Turn into an observed bend on the open side before it leaves
            # the field of view, allowing for track response delay.
            self.turn = edge
        elif edge == -self.side and gap < .105:
            # On the obstacle side, first keep the line in view with a
            # shallow heading change. Delay the tight arc until abeam.
            body = self.spec["robot"]
            clearance = body["width_m"]/2 + body["clearance_margin_m"]
            if -gap < clearance:
                return edge*.2 if projected_yaw*edge < .30 else 0.
            self.turn = edge
        elif gap > -.02:
            return float(np.clip(6*(self.side*self.offset-self.y)-2.4*projected_yaw, -.4, .4))
        self.enter("return")
        return None

    def _committed_turn(self):
        # A camera-confirmed bend may be briefly hidden by the near edge of
        # the frame. Never restart the occlusion timer on a phase change.
        return self.phase == "return" and self.turn != 0 and self.elapsed < 1.2

    def _yaw(self, road, twist):
        if self.phase == "follow" and self.mode == "avoid" and self.target and road["pwm"]:
            self.enter("out")
        projected_yaw = self.yaw + self.tau*twist[1]
        if self.phase == "out":
            # Include the pending response of the tracks before changing curvature.
            projected_y = self.y+(self.tau+.05)*twist[0]*math.sin(self.yaw)
            if self.side*projected_y+.10*(1-math.cos(projected_yaw)) < self.offset:
                return self.side*.8
            self.enter("align")
        if self.phase == "align":
            if self.side*projected_yaw > .055:
                return -self.side*.8
            self.enter("along")
        if self.phase == "along":
            command = self._merge(road, projected_yaw)
            if command is not None:
                return command
        if self.phase == "return":
            self.reacquired = self.reacquired+1 if road["pwm"] else 0
            if self._committed_turn() and projected_yaw*self.turn < (1.05 if not road["pwm"] else .55):
                return self.turn*.8
            behind = ((self.x-self.target[0])*math.cos(self.yaw)
                      + (self.y-self.target[1])*math.sin(self.yaw))
            if self.reacquired >= 4 and self.elapsed >= 2. and behind > .08:
                self.enter("resumed")
        if not road["pwm"]:
            return None
        # Same left/right sign and curvature as the selected real controller,
        # projected onto the low-speed track commands in the v6 contract.
        left, right = [motor_target(pwm,self.drive[k+"_gain"],self.drive,k)
                       for pwm,k in zip(road["pwm"], ("left","right"))]
        mean = max(.02, (left+right)*.5)
        return float(np.clip(.08*(right-left)/(mean*self.drive["effective_track_separation_m"]), -.8,.8))

    def choose(self, logits, motions, road, twist):
        try:
            a = validate(np.asarray(motions)[None], self.spec, 1)[0]
        except (ValueError, TypeError):
            return stop("invalid_motion_input")
        if np.shape(logits) != (1,len(a),3) or not np.isfinite(logits).all():
            return stop("invalid_output")
        self.detect(road)
        if self.phase == "brake":
            if self.elapsed < .29:
                return stop("contact_brake")
            self.enter("back")
        if self.phase == "back":
            # Simulation-only backing on the short approach just traversed.
            # v6 contains no reverse candidate, so this is never a learned action.
            if self.elapsed > 4.6:
                self.failed = True
                return stop("maneuver_limit")
            if self.x+self.tau*twist[0] > self.retreat_end:
                w = float(np.clip(-2*self.yaw,-.4,.4))
                lp, rp = velocity_commands(-.06,w,self.drive)
                return dict(action="sim_back", reason="contact_back", speed_mps=-.06,
                            yaw_rate_rps=w, left_pwm=lp, right_pwm=rp)
            self.retreated = True
            self.enter("settle")
        if self.phase == "settle":
            if self.elapsed < .49 or road["pwm"] is None:
                self.failed = self.elapsed > 1.5
                return stop("contact_settle")
            self.enter("out")
        yaw = self._yaw(road,twist)
        self.missing = 0 if road["pwm"] or road["cause"]=="reacquire" else self.missing+1
        bypassing = self.phase in ("out","align","along") or self._committed_turn()
        loss_limit = 22 if bypassing else 3
        if self.missing >= loss_limit:
            self.lost = True
            return stop("road_lost")
        if self.maneuver and self.elapsed > 5.:
            self.failed = True
            return stop("maneuver_limit")
        if yaw is None:
            self.reacquired = 0
            return stop("road_confirm" if road["cause"]=="reacquire" else "road_lost")
        # Never interpolate a collision score or turn an unknown arc into a free one.
        e = np.exp(logits[0]-logits[0].max(axis=1,keepdims=True))
        p = e/e.sum(axis=1,keepdims=True)
        t = self.spec["thresholds"]
        free = (p[:,0]>=t["clear_min"]) & (p[:,1]<=t["blocked_max"]) & (p[:,2]<=t["unknown_max"])
        # The evaluator verifies an empty scene before this explicit reference
        # run. Keep exactly the same steering projection for a paired comparison.
        if self.mode == "road_only":
            free = np.ones(len(a), dtype=bool)
        allowed = (a[:,0] > 0.) & (a[:,0] <= self.speed+1e-6)
        half = self.drive["effective_track_separation_m"]/2
        allowed &= ((abs(a[:,0]-a[:,1]*half) <= self.drive["max_track_speed_m_s"]*self.drive["left_gain"]+1e-6)
                    & (abs(a[:,0]+a[:,1]*half) <= self.drive["max_track_speed_m_s"]*self.drive["right_gain"]+1e-6))
        if not allowed.any():
            return stop("invalid_speed_limit")
        if not (free & allowed).any():
            return stop("head_blocked" if p[allowed,1].mean() >= p[allowed,2].mean() else "head_unknown")
        difference = abs(a[:,1]-yaw)
        allowed &= (difference <= .25) & (a[:,1]*yaw >= 0)
        if abs(yaw) > .14:
            allowed &= a[:,1]*yaw > 0
        indices = np.flatnonzero(allowed & free)
        if not len(indices):
            return stop("no_safe_turn")
        i = int(min(indices,key=lambda k: (difference[k],-p[k,0])))
        v,w = map(float,a[i,:2])
        left,right = velocity_commands(v,w,self.drive)
        return dict(action=candidate_names(self.spec)[i], candidate_index=i, motion=a[i].tolist(),
                    reason="road_only" if self.mode == "road_only" else
                           "avoid_arc" if self.maneuver else "rejoin_tracking",
                    target_yaw_rps=yaw, speed_mps=v, yaw_rate_rps=w, left_pwm=left,right_pwm=right)

    def summary(self):
        return dict(avoidance=self.mode, phase=self.phase, phase_events=self.events,
                    estimated_obstacle=self.target, backed_up=self.retreated,
                    estimated_lane_offset_m=self.lane, merge_turn=self.turn)
