"""Field estimates for forward skid steering; simulator world units scale with the mat."""
import json
import math
from functools import lru_cache
from pathlib import Path

BASE_PROFILE = Path(__file__).resolve().parent / "profiles/field_drive.json"
LOW_PROFILE = BASE_PROFILE.with_name("field_drive_v2.json")
PROFILE = BASE_PROFILE.with_name("field_drive_v3.json")
POSITIVE = ("speed_W_s","yaw_gain_rad_s","yaw_tau_s","accel_tau_s","brake_tau_s")


@lru_cache(maxsize=3)
def load_profile(path=PROFILE):
    p=json.loads(path.read_text(encoding="utf-8"))
    if p["version"] not in (1,2,3):
        raise ValueError("Invalid field drive profile")
    return p


def configured_drive(config, mode, snapshot=None):
    drive=config["drive"]
    # Early field-clock recordings stored no measured plant. An empty replay snapshot
    # preserves their nominal physics, while None selects the current default.
    if mode=="legacy" or (mode=="field" and snapshot=={}):
        return drive
    if mode!="field":
        raise ValueError("Unknown drive profile")
    params=dict(snapshot if snapshot is not None else load_profile()["parameters"])
    if not all(math.isfinite(params[k]) and params[k]>0 for k in POSITIVE) or not math.isfinite(params["yaw_trim_rad_s"]):
        raise ValueError("Invalid field drive parameters")
    low=params.get('low_forward')
    if low and not (0 < low['peak_pwm'] < low['fade_end_pwm'] <= 1 and
                    0 <= low['left_turn_threshold'] < 1 and
                    all(math.isfinite(low[k]) and low[k]>0 for k in ('speed_W_s','left_yaw_gain_rad_s'))):
        raise ValueError("Invalid low-PWM response")
    high = params.get('high_forward')
    if high:
        gains = (high['left_yaw_gain_rad_s'], high['right_yaw_gain_rad_s'])
        if not (0 <= high['onset_pwm'] < high['full_pwm'] <= 1
                and all(math.isfinite(gain) and gain > 0 for gain in gains)
                and abs(high['mid_yaw_curve_rad_s']) <= min(gains)
                and math.isfinite(high['pivot_offset_W'])):
            raise ValueError("Invalid high-PWM response")
    return dict(drive, field=params, map_side_m=config["track"].get("map_side_m",1.))


def high_weight(left, right, high):
    if not high or min(left, right) < 0:
        return 0.
    return min(1., max(0., (max(left, right)-high['onset_pwm'])/(high['full_pwm']-high['onset_pwm'])))


def targets(left,right,config):
    params=config['field']
    # Only forward running and coasting were captured. Other quadrants retain the original motor map.
    dead=config['motor_deadband']
    def normalized(command):
        return math.copysign(max(0.,min(1.,abs(command))-dead)/(1.-dead),command)
    l,r=normalized(left),normalized(right)
    if l<0 or r<0:
        vl=l*config['left_gain']*config['max_track_speed_m_s']
        vr=r*config['right_gain']*config['max_track_speed_m_s']
        return .5*(vl+vr),(vr-vl)/config['effective_track_separation_m'],config['time_constant_s']
    mean=(l+r)*.5
    speed_gain=params['speed_W_s']
    diff=r-l
    yaw=params['yaw_gain_rad_s']*diff + params['yaw_trim_rad_s']*mean
    low=params.get('low_forward')
    peak=max(left,right)
    if low and peak < low['fade_end_pwm']:
        # The low-speed run observed forward motion and positive (left) turns only.
        weight=min(peak/low['peak_pwm'], (low['fade_end_pwm']-peak)/(low['fade_end_pwm']-low['peak_pwm']))
        speed_gain += weight*(low['speed_W_s']-speed_gain)
        if diff>0:
            measured=low['left_yaw_gain_rad_s']*max(0.,diff-low['left_turn_threshold'])
            yaw += weight*(measured-params['yaw_gain_rad_s']*diff)
    high = params.get('high_forward')
    weight = high_weight(left, right, high)
    if weight:
        gain = high['left_yaw_gain_rad_s'] if diff >= 0 else high['right_yaw_gain_rad_s']
        gain += high['mid_yaw_curve_rad_s']*(1.-abs(diff))
        yaw += weight*(gain-params['yaw_gain_rad_s'])*diff
    return speed_gain*config['map_side_m']*mean, yaw, params['yaw_tau_s']
