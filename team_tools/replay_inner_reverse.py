"""Replay one road ZIP on paired real sessions, including its motor worker on a memory-only driver."""
import argparse
from collections import Counter
from contextlib import nullcontext
from io import StringIO
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
import onnxruntime as ort

from field_recordings import load, records, save, sha
from replay_bottom_center import audit


class RecordedPipe:
    def __init__(self, rows):
        self.rows = iter(rows)
        self.pending = next(self.rows, None)
        self.now = self.pending["sent"] if self.pending else 0.

    def register(self, *_):
        pass

    def poll(self, timeout_ms):
        if self.pending is None:
            return [(0, 16)]
        if timeout_ms is not None and self.pending["sent"] > self.now + timeout_ms/1000.:
            self.now += timeout_ms/1000.
            return []
        self.now = self.pending["sent"]
        return [(0, 1)]

    def readline(self):
        frame = self.pending
        self.pending = next(self.rows, None)
        return ("{:.9f} {:.6f} {:.6f} {}\n".format(
            frame["capture"], *frame["new"], frame["frame"])).encode("ascii")


def check_motor(hardware, rows):
    pipe = RecordedPipe(rows)
    calls, reports = [], []
    class MemoryMotor:
        def stop(self):
            pass
        def set_motors(self, left, right):
            calls.append((left, right))
    poll = SimpleNamespace(poll=lambda:pipe, POLLIN=1, POLLHUP=16, POLLERR=8, POLLNVAL=32)
    with patch.object(hardware,"select",poll), patch.object(hardware,"time",SimpleNamespace(monotonic=lambda:pipe.now)), \
         patch.object(hardware,"motor_lock",lambda _:nullcontext()):
        hardware.motor_worker(pipe,"unused",robot_factory=MemoryMotor,status=StringIO(),report=lambda *r:reports.append(r))
    expected = [(r["frame"], *r["new"]) for r in rows if any(r["new"])]
    actual = [(r[2],r[4],r[5]) for r in reports if r[1]=="fresh_command"]
    if actual != expected or calls != [r[1:] for r in expected]:
        raise ValueError("The packaged worker and the recorded-time dispatch disagree")
    return dict(moving_calls=len(calls), signed_calls=sum(min(x)<0. for x in calls),
                expiries=sum(r[1]=="lease_expired" for r in reports))


def intervals(rows, condition):
    result = []
    for j,row in enumerate(rows):
        if condition(row):
            if not j or not condition(rows[j-1]) or rows[j-1]["frame"]+1 != row["frame"]:
                result.append([j,j])
            result[-1][1] = j
    return result


def dispatch_slider_changes(frames, clamp):
    """A slider drop during dispatch is confirmed by its clamp and the next read."""
    changes = {}
    for current, following in zip(frames, frames[1:]):
        speed = following["slider_pwm"]
        policy = current.get("policy_pwm")
        if (following["frame"] != current["frame"] + 1 or not policy
                or not 0. < speed < current["slider_pwm"] or max(policy) <= speed):
            continue
        limited = [round(v,6) for v in clamp(*policy,speed)]
        if limited == current["command_pwm"]:
            changes[current["frame"]] = speed
    return changes


class Review:
    def __init__(self, clamp, dispatch_changes=None):
        self.clamp = clamp
        self.dispatch_changes = dispatch_changes or {}
        self.rows = []
        self.path_mismatches = 0

    def observe(self, f, ctl, pair):
        old = tuple(f["command_pwm"])
        sent, captured = f["command_sent_mono_s"], f["capture_mono_s"]
        new = (0.,0.) if pair is None or sent-captured >= .20 else self.clamp(*pair, self.dispatch_changes.get(f["frame"], f["slider_pwm"]))
        new = tuple(round(float(x),6) for x in new)
        observed = ctl.observation or {}
        previous = f["track_observation"]
        a, b = np.asarray(previous.get("path") or []), np.asarray(observed.get("path") or [])
        if a.shape != b.shape or not np.allclose(a,b,rtol=0.,atol=.001):
            self.path_mismatches += 1
        contact = observed.get("bottom_contact")
        choice = ctl.choice or {}
        state = observed.get("bottom_source")
        self.rows.append(dict(speed=f["slider_pwm"], state=state, streak=observed.get("bottom_streak", 0),
            fork_confirmed=observed.get("fork_confirmed",False), reason=choice.get("inner_reverse_reason"),
            extra=choice.get("center_return_turn",0.), rejoin_state=choice.get("rejoin_state"),
            rejoin_turn_delta=choice.get("rejoin_turn_delta",0.), projected_error_px=choice.get("projected_error_px"),
            frame=f["frame"], capture=captured, sent=sent, old=old, new=new,
            x=None if contact is None else contact["x"], phase=(ctl.choice or {}).get("inner_reverse_phase","off"),
            fork=bool(observed.get("fork_bands")) or observed.get("direction")=="yellow_through"
                 or state not in (None, "single")))

    def probes(self, labels):
        by_id = {r["frame"]:r for r in self.rows}
        def window(bounds):
            return [by_id[i] for i in range(bounds[0],bounds[1]+1)]
        def effort(r, key):
            return (r[key][1]-r[key][0])/r["speed"]
        result = {}
        if "bottom_x" in labels:
            result["bottom_x"] = {i:dict(expected=x, read=by_id[int(i)]["x"]) for i,x in labels["bottom_x"].items()}
        merged = [by_id[i] for i in labels.get("unresolved", ())]
        result["merged_probes"] = [dict(frame=r["frame"], x=r["x"], extra=r["extra"], pwm=r["new"],
                                          state=r["state"]) for r in merged]
        if "reverse_window" in labels:
            result["negative_in_window"] = [r["frame"] for r in window(labels["reverse_window"]) if min(r["new"]) < 0.]
        if "bias_window" in labels:
            rs = window(labels["bias_window"])
            old, new = (np.array([effort(r,k) for r in rs]) for k in ("old","new"))
            result["bias"] = dict(frames=len(rs), old_median=float(np.median(old)), new_median=float(np.median(new)),
                                  paired_median_delta=float(np.median(new-old)))
        if "turn_windows" in labels:
            turns = []
            for bounds in labels["turn_windows"]:
                first = [next((r for r in window(bounds) if effort(r,k) >= labels["turn_strength"]), None)
                         for k in ("old", "new")]
                before, after = first
                turns.append(dict(window=bounds, first_recorded=before["frame"] if before else None,
                                  first_candidate=after["frame"] if after else None,
                                  advance_frames=before["frame"]-after["frame"] if all(first) else None,
                                  advance_ms=1000.*(before["sent"]-after["sent"]) if all(first) else None))
            result["turns"] = turns
        return result

    def result(self, hardware):
        rows = self.rows
        sat = intervals(rows, lambda r: max(r["old"])>0. and min(r["old"])==0.)
        rev = intervals(rows, lambda r: min(r["new"])<0.)
        pulses = []
        for start,last in rev:
            batch=rows[start:last+1]
            p=batch[0]
            end=rows[last+1]["sent"] if last+1<len(rows) else None
            inside = 0 if p["new"][0] < 0. else 1
            prior = rows[start-1] if start else None
            neutral = bool(prior and prior["frame"]+1 == p["frame"] and prior["phase"] == "neutral"
                           and prior["new"][inside] == 0. and prior["new"][1-inside] > 0.)
            pulses.append(dict(neutral_frame=prior["frame"] if neutral else None,
                minimum_streak=min(r["streak"] for r in batch), first=p["frame"],last=batch[-1]["frame"],side="left" if p["new"][0]<0 else "right",
                negative_frames=len(batch),duration_to_next_command_s=None if end is None else end-p["sent"],
                minimum_pwm=min(min(r["new"]) for r in batch),first_pwm=p["new"],first_recorded_pwm=p["old"],
                actual_bottom_x=[r["x"] for r in batch]))
        saturated = []
        for start,last in sat:
            batch=rows[start:last+1]
            xs=[r["x"] for r in batch if r["x"] is not None]
            saturated.append(dict(first=batch[0]["frame"],last=batch[-1]["frame"],count=len(batch),
                duration_to_next_command_s=rows[last+1]["sent"]-batch[0]["sent"] if last+1<len(rows) else None,
                bottom_px_range=[min(xs),max(xs)] if xs else None))
        moving=[r for r in rows if any(r["old"])]
        signed=[r for r in rows if min(r["new"])<0.]
        return dict(moving=len(moving), negative_frames=len(signed), pulses=pulses, saturated_runs=saturated,
            phase_counts=dict(Counter(r["phase"] for r in rows)), selected_path_mismatches=self.path_mismatches,
            gate_changes=sum(any(r["old"])!=any(r["new"]) for r in rows),
            dispatch_changes=sum(r["old"]!=r["new"] for r in rows),
            outer_changes=sum(max(r["old"])!=max(r["new"]) for r in rows),
            unresolved_frames=sum(r["state"]=="fork_bottom_unresolved" for r in rows),
            unresolved_negative_frames=sum(r["state"]=="fork_bottom_unresolved" for r in signed),
            unresolved_center_commands=sum(r["state"]=="fork_bottom_unresolved" and r["extra"]!=0. for r in rows),
            unexpected_reverse_frames=sum((r["fork"] and not (r["state"]=="separate_fork"
                and r["fork_confirmed"] and r["streak"]>=3)) or r["x"] is None or
                (111.5-r["x"])*(r["new"][1]-r["new"][0])<=0. for r in signed),
            max_pwm_difference=max(max(abs(x-y) for x,y in zip(r["new"],r["old"])) for r in rows),
            moving_mean_wheel_command={k:float(np.mean([sum(r[k])/2 for r in moving])) for k in ("old","new")},
            memory_driver=check_motor(hardware,rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("recorded_archive",type=Path)
    p.add_argument("logs",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("sessions",nargs="+")
    p.add_argument("--probes",type=Path,help="Fixed session windows and manual bottom labels")
    p.add_argument("--trace-dir",type=Path,help="Write per-frame contact and effective wheel commands for paired comparisons")
    variants=p.add_mutually_exclusive_group()
    variants.add_argument("--rejoin-gain",type=float,help="Override the measured mainline recovery gain for replay")
    variants.add_argument("--geometry-only",action="store_true",help="Only the new bottom association")
    variants.add_argument("--center-gain",type=float,help="Offline gain comparison with the same signed-PWM policy")
    args=p.parse_args()
    import json
    with ZipFile(args.recorded_archive) as z:
        recorded=json.loads(z.read("JETANK_Drive/drive.json"))
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory() as temp:
        with ZipFile(args.archive) as z:
            z.extractall(temp)
        folder=Path(temp)/"JETANK_Drive"
        kit=load(folder/"drive.json")
        if any(sha(folder/name)!=checksum for name,checksum in kit["files"].items()):
            raise ValueError("Kit contents do not match its manifest")
        sys.path.insert(0,str(folder))
        import mat_drive
        import drive_hardware
        from road_log import _image_stats
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=opts.inter_op_num_threads=1
        model=ort.InferenceSession(str(folder/"road.onnx"),opts,providers=["CPUExecutionProvider"])
        clamp=getattr(mat_drive,"limit_drive_speed",lambda l,r,s:(min(l,s),min(r,s)))
        # Keep the packaged identity and the effective offline settings separate.
        profile=kit["steering"].copy()
        if args.geometry_only or args.center_gain is not None:
            if not profile.get("verified_fork_bottom"):
                raise ValueError("These ablations require a package with foreground branch association")
            if args.geometry_only:
                profile.update(center_return_gain=0.,confirmed_fork_reverse=False)
            else:
                if not 0. <= args.center_gain <= 1.:
                    raise ValueError("Invalid center return gain")
                profile["center_return_gain"]=args.center_gain
            if "mainline_rejoin_gain" in profile:
                profile["mainline_rejoin_gain"]=0.
        if args.rejoin_gain is not None:
            if "mainline_rejoin_gain" not in profile or not 0. <= args.rejoin_gain <= 1.5:
                raise ValueError("Invalid mainline rejoin ablation")
            profile["mainline_rejoin_gain"]=args.rejoin_gain
        live_kit=dict(kit,steering=profile)
        labels=load(args.probes)["sessions"] if args.probes else {}
        results={}
        for key in args.sessions:
            stream=records(next(args.logs.glob("*"+key+".jsonl.gz")))
            changes=dispatch_slider_changes([e for e in stream if e["kind"]=="frame"],clamp)
            review=Review(clamp,changes)
            result=audit(args.logs,key,{},0.,recorded["controller_sha256"],live_kit,model,mat_drive.MatDrive,_image_stats,review)
            result["wheel_commands"]=review.result(drive_hardware)
            if key in labels:
                result["probes"]=review.probes(labels[key])
            result["dispatch_slider_changes"]=changes
            if args.trace_dir:
                save(args.trace_dir/(key+".json"),review.rows)
            results[key]=result
        save(args.output,dict(zip_sha256=sha(args.archive), controller=kit["controller_sha256"], model=kit["model_sha256"],
                              motor="memory-only",effective_steering=profile,sessions=results))


if __name__ == "__main__":
    main()
