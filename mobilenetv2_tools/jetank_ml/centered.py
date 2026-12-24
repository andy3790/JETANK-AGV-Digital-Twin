"""Short local road trace in chassis coordinates. Inputs are camera predictions and applied PWM."""
import math

import numpy as np

from .camera import pixels_to_ground


class CenterPolicy:
    def __init__(self, camera, drive, integrate, velocity_commands, lookahead=.10,
                 curve_scale=.70, history=True, edge_band=(.93, .988), entry_margin=.020, edge_lead_s=0., corner_timing=None, teaching_map=None):
        if not .05 <= lookahead <= .18 or not 0 < curve_scale <= 1:
            raise ValueError("Invalid chassis tracking settings")
        if edge_band is not None and not (0 <= edge_band[0] < edge_band[1] <= 1):
            raise ValueError("Invalid camera edge band")
        if not 0 <= entry_margin <= .06:
            raise ValueError("Invalid corner entry margin")
        self.camera = camera
        self.drive = drive
        self.integrate = integrate
        self.velocity_commands = velocity_commands
        self.lookahead = float(lookahead)
        self.curve_scale = float(curve_scale)
        self.history = history
        self.edge_band = edge_band
        self.entry_margin = entry_margin
        if not 0 <= edge_lead_s <= .4:
            raise ValueError("Invalid camera edge lead time")
        self.edge_lead_s = edge_lead_s
        self.corner = dict(corner_timing or {})
        if self.corner:
            if not 0 <= self.corner["outside_m"] <= .055 or not 0 < self.corner["memory_s"] <= 15:
                raise ValueError("Invalid corner reserve")
            lo, hi = self.corner["starting_band"]
            if not 0 <= lo < hi <= 1:
                raise ValueError("Invalid startup margin")
        self.navigator=None
        if teaching_map:
            from .taught_curve import TaughtNavigator
            self.navigator=TaughtNavigator(teaching_map,camera,self.corner)
        self.reset()

    def reset(self):
        if self.navigator is not None:self.navigator.reset()
        self.trace = np.empty((0, 4), dtype=float)  # forward, left, quality, observation time
        self.velocity = (0., 0.)
        self.applied = (0., 0.)
        self.previous_time = None
        self.last_edge_observation = None
        self.edge_rate = 0.
        self.turn_memory = 0.
        self.active_since = self.hint_time = None
        self.previous_target = None
        self.choice = None

    def record_applied(self, pair):
        self.applied = tuple(float(v) for v in pair)

    def advance(self, now):
        if self.previous_time is None:
            self.previous_time = now
            return
        dt = now - self.previous_time
        self.previous_time = now
        if dt <= 0 or dt > .20:
            self.reset()
            self.previous_time = now
            return
        step, self.velocity = self.integrate(dict(x=0., y=0., yaw=0.), self.velocity,
                                              self.applied[0], self.applied[1], dt, self.drive)
        if self.navigator is not None:self.navigator.transport(step)
        c, s = math.cos(step["yaw"]), math.sin(step["yaw"])
        rotation = np.array([[c, -s], [s, c]])
        offset = np.array([step["x"], step["y"]])
        if self.previous_target is not None:
            self.previous_target = (self.previous_target - offset) @ rotation
        if len(self.trace):
            self.trace[:, :2] = (self.trace[:, :2] - offset) @ rotation
            self.trace = self.trace[(self.trace[:, 0] >= -.035) & (now-self.trace[:, 3] <= 7.)]

    def local_target(self):
        xy = self.trace[:, :2]
        radius = np.linalg.norm(xy, axis=1)
        band = (np.abs(radius-self.lookahead) < .035) & (xy[:, 0] > .25*self.lookahead)
        if band.sum() < 4:
            return None
        points, radii = xy[band], radius[band]
        if radii.min() > self.lookahead+.008 or radii.max() < self.lookahead-.008:
            return None
        angles = np.arctan2(points[:, 1], points[:, 0])
        if self.previous_target is not None:
            prior = math.atan2(self.previous_target[1], self.previous_target[0])
            keep = np.abs(angles-prior) < .85
            if keep.sum() >= 4:
                points, radii, angles = points[keep], radii[keep], angles[keep]
            else:
                keep = np.ones(len(points),dtype=bool)
        else:
            keep = np.ones(len(points),dtype=bool)
        dx = radii-self.lookahead
        weights = self.trace[band, 2][keep] / (1+(dx/.017)**2)
        # A small local angular slope follows curved tape; MAD rejection suppresses a stray branch.
        coef = self.fit(dx, angles, weights)
        residual = np.abs(angles-coef[0]-coef[1]*dx)
        mask = residual <= max(.045, 2.8*float(np.median(residual)))
        if mask.sum() >= 4:
            coef = self.fit(dx[mask], angles[mask], weights[mask])
        angle = float(coef[0])
        return self.lookahead*np.array([math.cos(angle), math.sin(angle)])

    @staticmethod
    def fit(dx, y, w):
        mx, my = np.average(dx,weights=w), np.average(y,weights=w)
        slope = np.sum(w*(dx-mx)*(y-my)) / (np.sum(w*(dx-mx)**2)+1e-6)
        return my-slope*mx, slope

    def body_offset(self):
        """Fit the road intercept using observations transported to the underbody area."""
        xy=self.trace[:,:2]
        near=(np.abs(xy[:,0])<.035)&(np.abs(xy[:,1])<.070)
        if np.count_nonzero(near)<4:
            return 0.
        x,y=xy[near].T
        if np.min(x)>.009 or np.max(x)<-.009:
            return 0.
        weights=self.trace[near,2]/(1+(x/.017)**2)
        intercept,slope=self.fit(x,y,weights)
        residual=np.abs(y-intercept-slope*x)
        keep=residual <= max(.003,2.7*np.median(residual))
        if keep.sum()>=4:
            intercept,_=self.fit(x[keep],y[keep],weights[keep])
        return float(np.clip(intercept,-.03,.03))

    def select(self, points, scores, valid, slider, now, rgb=None):
        self.advance(now)
        ground = pixels_to_ground(points[valid], self.camera)
        if not np.isfinite(ground).all() or ground[0, 0] <= 0:
            raise ValueError("No forward ground waypoint")
        target = ground[0]
        phase = "current"
        if self.history:
            quality = np.asarray([1., .65, .35])[valid]*scores[valid]**2
            samples = np.column_stack((ground, quality, np.full(len(ground), now)))
            self.trace = np.concatenate((self.trace, samples))
            local = self.local_target()
            if local is not None:
                target, phase = local, "history"
        self.previous_target = target.copy()
        bias = 0.
        if phase=="history" and self.entry_margin:
            # Reserve turning room on the approach when the downstream path bends
            # away from the close target. The offset vanishes on a straight.
            bearings = np.arctan2(ground[:,1], ground[:,0])
            delta = bearings - math.atan2(target[1],target[0])
            bend = float(delta[np.argmax(np.abs(delta))])
            bias = self.entry_margin*float(np.clip(bend/.33,-1.,1.))
            target = target.copy()
            target[1] -= bias
        if self.corner:
            # On the approach, reserve space on the outside of the observed bend.
            # The weakly held direction takes the chassis back to the stripe after the bend.
            bearings = np.arctan2(ground[:,1],ground[:,0])
            hint = float(bearings[np.argmax(np.abs(bearings))])
            if self.active_since is None:
                self.active_since = self.hint_time = now
            dt = max(0.,now-self.hint_time)
            self.hint_time = now
            if abs(hint) > .16:
                desired = float(np.clip(hint/.33,-1.,1.))
                self.turn_memory += (1-math.exp(-dt/.09))*(desired-self.turn_memory)
            else:
                self.turn_memory *= math.exp(-dt/self.corner["memory_s"])
            if phase == "history":
                extra = self.corner["outside_m"]*self.turn_memory
                target = target.copy()
                target[1] -= extra
                bias += extra
        raw_k = float(2*target[1]/max(float(target @ target), 1e-8))
        underbody=0.
        if phase=="history" and (self.corner.get("body_gain_per_m2",0.) or self.corner.get("adaptive_span",0.)):
            underbody=self.body_offset()
            raw_k += self.corner.get("body_gain_per_m2",0.)*underbody
        navigation={}
        if self.navigator is not None:
            if rgb is None:raise ValueError("Onboard RGB required for taught corners")
            take,navigation=self.navigator.command(rgb)
            if take is not None:
                raw_k=take;phase="taught"
        separation = self.drive["effective_track_separation_m"]
        curvature = float(np.clip(raw_k, -2/separation, 2/separation))
        # Close the visual feedback loop before the mandatory near row leaves the frame.
        offset = (self.camera["cx"]-points[0, 0]) / (self.camera["width"]/2.)
        if self.edge_lead_s:
            # Compensate measured track-response lag only while the near row moves towards an edge.
            if self.last_edge_observation is not None:
                past_t, past_x = self.last_edge_observation
                dt = now-past_t
                if 0 < dt <= .20:
                    alpha = -math.expm1(-dt/.11)
                    self.edge_rate += alpha*(np.clip((offset-past_x)/dt,-2.,2.)-self.edge_rate)
            self.last_edge_observation = (now,offset)
            outward = max(0.,float(np.sign(offset)*self.edge_rate))
            offset += np.sign(offset)*min(.18,self.edge_lead_s*outward)
        if self.edge_band is not None:
            lo,hi = self.edge_band
            if self.corner:
                warm = min(1.,max(0.,(now-self.active_since-.75)/1.7))
                if phase=="current":
                    warm = 0.
                cold_lo,cold_hi = self.corner["starting_band"]
                lo,hi = cold_lo+warm*(lo-cold_lo),cold_hi+warm*(hi-cold_hi)
                # If the chassis is cutting into the bend, allow the near row to move
                # farther toward the edge before requesting still more inward yaw.
                side = float(np.sign(offset))
                inward = -side*underbody
                relax = self.corner.get("adaptive_span",0.)*float(np.clip((inward-.001)/.012,0.,1.))
                lo,hi = min(.955,lo+relax),min(.994,hi+.72*relax)
            edge = np.clip((abs(offset)-lo)/(hi-lo),0.,1.)
            if edge>0:
                side = 1. if offset>0 else -1.
                curvature = side*max(side*curvature, float(edge)*2/separation)
        turn_fraction = min(1., abs(curvature)*separation/2)
        scale = 1-(1-self.curve_scale)*turn_fraction
        if (phase == "current" and self.history) or not any(valid[1:]):
            scale = min(scale, .65)
        dead = self.drive["motor_deadband"]
        maximum = self.drive["max_track_speed_m_s"]
        wheel_gains = np.array([self.drive["left_gain"], self.drive["right_gain"]])
        v = maximum*wheel_gains.min()*max(0., slider-dead)/(1-dead)*scale
        cap = min(1., slider*(1+1./3.))
        limits = maximum*wheel_gains*max(0., cap-dead)/(1-dead)
        factors = np.maximum(0., [1-curvature*separation/2, 1+curvature*separation/2])
        positive = factors > 1e-8
        v = min(v, float((limits[positive]/factors[positive]).min()))
        pwm = self.velocity_commands(v, v*curvature, self.drive)
        self.choice = dict(action="center_"+phase, target_body_m=target.tolist(),
                           ground_waypoints_m=ground.tolist(), tracking_phase=phase,
                           curvature_per_m=curvature, requested_curvature_per_m=raw_k,
                           speed_mps=v, yaw_rate_rps=v*curvature, curve_scale=scale,
                           estimated_track_mps=list(self.velocity), entry_offset_m=bias, history_points=len(self.trace), edge_rate_per_s=float(self.edge_rate), underbody_offset_m=underbody)
        self.choice.update(navigation)
        return tuple(max(0.,float(v)) for v in pwm), self.choice["action"]
