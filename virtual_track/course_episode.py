"""Course scoring only. No map-derived targets or labels reach the controller."""
import math

from course import fork_offset, SIDES
from sim_core import Episode


class CourseEpisode(Episode):
    def __init__(self, frame, config, obstacles, seconds, dt, stall_seconds, spec):
        self.course = frame["course"]
        super().__init__(frame,config,obstacles,seconds,dt,stall_seconds,motion_spec=spec)
        self.evaluation_version = "collision-course-v1"
        self.route_length = self.course["finish"]-self.course["start"]
        self.stages = [dict(s, status="pending") for s in self.course["stages"]]
        self.next_stage = 0
        self.braked_at = None
        self.front_gap = None

    def nearest(self):
        x, y = self.pose["x"], abs(self.pose["y"])
        offset = max((fork_offset(x-x0) for x0 in self.course["forks"]), default=0.)
        # Cross section of both lanes. Never use an implicit closing segment.
        return abs(y-offset), 0, max(0.,x-self.course["start"])/self.lengths[0]

    def passed(self, stage):
        stage.update(status="passed", time_s=self.time, step=self.steps)
        self.next_stage += 1

    def check_route(self):
        if self.off:
            self.termination = "off_track"
            return
        stage = self.stages[self.next_stage]
        x, y, yaw = (self.pose[k] for k in ("x","y","yaw"))
        kind = stage["kind"]
        robot = self.config["robot"]
        half_x = (abs(math.cos(yaw))*robot["length_m"] + abs(math.sin(yaw))*robot["width_m"])/2
        if kind == "stop":
            self.front_gap = self.course["stop_x"] - x - half_x
            return
        if kind in ("fork","gap"):
            if kind=="fork" and "entry" not in stage and x >= stage["x"]-.24:
                stage["entry"] = SIDES[1 if y > 0 else -1] if abs(y) > .02 else "중앙"
                stage["entry_step"] = self.steps
            if x < stage["x"]:
                return
            if "crossing_y_m" not in stage:
                stage.update(crossing_y_m=y, crossing_step=self.steps)
                if kind=="fork" and stage["side"]*y <= .055:
                    self.termination = "wrong_branch"
                    return
                if kind=="gap" and abs(y) >= stage["width_cm"]/200:
                    self.termination = "missed_gate"
                    return
            far = max(o["x"]+o["length"]/2 for o in self.obstacles if o["name"] in stage["objects"])
            if x-half_x < far:
                return
        elif x < stage["x"]:
            return
        elif abs(y) > .075 or math.cos(yaw) <= 0:
            self.termination = "missed_gate"
            return
        self.passed(stage)
        if kind == "goal":
            self.termination = "goal_reached"

    def advance(self, command, inference_ms=0.):
        index = self.next_stage
        row = super().advance(command, inference_ms)
        if not self.termination and self.front_gap is not None:
            # No credit for an initial freeze, unknown scene, or coasting near a wall.
            if (0 < self.front_gap <= .20 and self.distance >= .10 and max(map(abs,self.velocities)) < .005
                    and command["action"]=="stop" and command["reason"]=="head_blocked"):
                if self.braked_at is None:
                    self.braked_at = self.time
                if self.time-self.braked_at >= 1.-1e-8:
                    self.passed(self.stages[index])
                    self.termination = "safe_stop"
            else:
                self.braked_at = None
        row.update(stage=index, termination=self.termination)
        return row

    def summary(self):
        report = super().summary()
        success = self.termination in ("safe_stop","goal_reached") and not self.contacts
        stages = [dict(s) for s in self.stages]
        if self.next_stage < len(stages):
            stages[self.next_stage].update(status="failed", step=max(0,self.steps-1), time_s=self.time)
        return dict(report, course=self.course["mode"], stages=stages, success=success,
                    front_gap_m=self.front_gap, completion_fraction=1. if success else report["completion_fraction"])
