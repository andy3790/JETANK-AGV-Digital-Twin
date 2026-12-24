"""Publish only consecutive independent, evidenced physical speed levels for one frozen artifact."""
import argparse
from pathlib import Path
from field_recordings import load,save


def qualify(reports):
    if not reports:
        raise ValueError("At least one physical speed-level report is required")
    first=reports[0];seen=set();passed=None;failed=None
    for index,r in enumerate(reports):
        expected=round(.40+.05*index,2)
        if expected>1 or failed is not None or not r.get("physical") or abs(r["pwm"]-expected)>.0001:
            raise ValueError("Speed levels must start at 0.40, run in order and stop on first failure")
        if any(r[k]!=first[k] for k in ("model_sha256","controller_sha256")):
            raise ValueError("Different frozen driving artifacts")
        ids=set(r["run_ids"])
        if not ids or seen & ids:
            raise ValueError("Reused physical session")
        seen.update(ids)
        criteria=r["physical_criteria"]
        keys=("six_laps","straight_actual_pwm","uninterrupted","merge_to_next_corner","ten_off_track","stop_and_restart","visible_mean_below_13")
        if index:
            keys=("six_laps","straight_actual_pwm","uninterrupted")
        eligible=r["adoption_criteria_met"] if index==0 else r.get("simulation_laps_and_merge",r["adoption_criteria_met"])
        if eligible and all(criteria.get(k) is True for k in keys):
            passed=expected
        else:
            failed=expected
    return dict(physical=True,controller_sha256=first["controller_sha256"],model_sha256=first["model_sha256"],
                highest_contiguous_pass_pwm=passed,first_failed_pwm=failed,run_ids=sorted(seen))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);p.add_argument("reports",type=Path,nargs="+")
    a=p.parse_args();save(a.out,qualify([load(f) for f in a.reports]))
