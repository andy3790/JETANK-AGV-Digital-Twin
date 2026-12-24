"""Reference print, 310 by 268 logical units. No measurement from the PC enters control."""
from math import atan2, degrees, hypot, isfinite

# From the printed mat and virtual_track/assets/reference_paths.json. These are
# display footprints and centre lines, not admission zones for motor commands.
AREAS = dict(orange=(134, 20, 48, 42), green=(23, 67, 49, 40),
             purple=(22, 162, 50, 40), blue=(78, 208, 48, 40),
             red=(187, 207, 47, 40), home=(242, 113, 48, 41))
DOTS = dict(orange=(158, 40), green=(48, 87), inner=(68, 134), purple=(48, 182),
            blue=(102, 228), red=(210, 227), outer=(288, 170), home=(265, 133))
LABELS = dict(orange="주황", green="녹색", inner="좌측 분기", purple="보라",
              blue="파랑", red="빨강", outer="우측 분기", home="노랑")
COLORS = dict(orange="#F39636", green="#36A878", purple="#9563CF",
              blue="#3988E1", red="#E65758", home="#F7CB39")
# A path traced through the X at yellow continues above the home stop.
NORTH = [(265,133),(254,128),(244,119),(237,106),(236,94),(239,80),(246,69),(256,58)]
ROADS = {
    "start-orange": [(265,133),(265,84),(264,74),(261,65),(256,58),(249,50),
                     (238,44),(227,41),(214,40),(158,40)],
    "orange-green": [(158,40),(94,40),(82,42),(70,47),(60,54),(53,64),(49,75),(48,87)],
    "green-purple": [(48,87),(48,108),(48,161),(48,182)],
    "green-inner": [(48,87),(48,108),(57,115),(64,123),(67,129),(68,134)],
    "inner-purple": [(68,134),(67,139),(64,145),(58,152),(48,161),(48,182)],
    "purple-blue": [(48,182),(49,195),(53,205),(60,214),(70,221),(80,226),(91,228),(102,228)],
    "blue-red": [(102,228),(210,227)],
    "red-home": [(210,227),(227,226),(240,223),(250,216),(257,208),(262,198),(265,186),(265,133)],
    "red-outer": [(210,227),(227,226),(240,223),(250,216),(264,204),(279,193),
                  (286,181),(288,170)],
    "outer-home": [(288,170),(287,162),(281,149),(265,133)]
}

# Integrals of mean PWM (seconds) derived from track04 and existing approach
# offsets. Tune display stations from the projected centre of track04 alone.
# The vehicle can pass a pad centre before the approach controller stops.
# Never replace these stations with the stop controller's trigger distances.
EXITS = (0., 3.60, 6.51, 10.51, 12.70, 15.86)
STATIONS = dict(start=0., orange=3.70, green=7.08, inner=8.24,
                purple=9.32, blue=10.88, red=12.68, outer=14.84, home=15.58)
# Launch above the yellow centre and stop on its outgoing line on recent laps.
DISPLAY_START = [(265,98)] + ROADS['start-orange'][1:]


def edges(spec):
    return [a+"-"+b for a, b in zip(spec["path"], spec["path"][1:])]


def interpolate(points, portion):
    spans = [hypot(x-u, y-v) for (x,y), (u,v) in zip(points, points[1:])]
    left = min(1., max(0., portion))*sum(spans)
    for i, length in enumerate(spans):
        if left <= length or i+1 == len(spans):
            (x,y), (u,v) = points[i:i+2]
            return [round(x+(u-x)*left/length, 2), round(y+(v-y)*left/length, 2),
                    round(degrees(atan2(v-y, u-x)), 1)]
        left -= length


def estimate(spec, stage, distance, since_exit):
    """Snap longitudinal progress to a confirmed marker exit, never snap to a goal."""
    if (not spec or type(stage) is not int or not 0 <= stage < len(EXITS)
            or not all(isfinite(n) and n >= 0 for n in (distance, since_exit))
            or since_exit > distance+.001):
        return None
    progress = EXITS[stage]+since_exit if stage else distance
    for a, b in zip(spec["path"], spec["path"][1:]):
        segment = a+"-"+b
        points = DISPLAY_START if a == 'start' else ROADS[segment]
        if progress <= STATIONS[b]:
            ratio = (progress-STATIONS[a])/(STATIONS[b]-STATIONS[a])
            break
        if b == spec["goal"]:
            # Keep following the lane in the approach zone, without
            # recording a downstream passage or deciding arrival here.
            extra = progress-STATIONS[b]
            if b == 'home' and extra <= .98:
                points, ratio = [(265,133),(265,98)], extra/.88
            elif extra <= .65:
                next_stop = dict(orange='green',green='purple',inner='purple',purple='blue',
                                 blue='red',red='home',outer='home')[b]
                points = ROADS[b+'-'+next_stop]
                ratio = extra/(STATIONS[next_stop]-STATIONS[b])
            else:
                return None
            break
    else:
        return None
    return dict(xyh=interpolate(points,ratio),segment=segment,anchor=stage,
                source="landmark_pwm" if stage else "pwm")


def replay_point(point):
    """Map old external recordings to the display only."""
    x, y = point
    return [round(48+(x-285)*217/670, 2), round(40+(y-65)*188/540, 2), 0.]


def valid_pose(pose):
    if not isinstance(pose, dict) or pose.get("segment") not in ROADS:
        return False
    xyh = pose.get("xyh")
    return (isinstance(xyh, list) and len(xyh) == 3
            and all(type(v) in (float, int) and isfinite(v) for v in xyh)
            and 0 <= xyh[0] <= 310 and 0 <= xyh[1] <= 268 and abs(xyh[2]) <= 180
            and pose.get("source") in ("landmark_pwm", "pwm"))
