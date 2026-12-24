"""Choose corner timing using only causal image-coordinate development simulations."""
import argparse
import concurrent.futures
import json
import math
from pathlib import Path
import sys
import numpy as np
from center_oracle import OracleImageRows,VectorEpisode


def run_trial(sc, reverse, params, field):
    sys.path.insert(0,str(field))
    from road_control import FieldController
    oracle=OracleImageRows(sc)
    ctl=FieldController("centered",dict(camera=sc["model"],drive=sc["config"]["drive"],edge_band=params["band"],
            entry_margin=params["margin"],edge_lead_s=params["lead"],corner_timing=params["corner"]),
            params["look"],params["speed"])
    ep=VectorEpisode(dict(layout=dict(points=sc["route"]),pose=sc["starts"][reverse]),sc["config"],sc["obstacles"],
                     seconds=110,dt=1/21,stall_seconds=8,bidirectional=True)
    edges=[];errors=[]
    while not ep.termination:
        xy,vis,road=oracle.observe(ep.pose)
        pwm,why=ctl.step(xy,vis,road,.39,10+ep.time,10+ep.time-.032)
        left,right=pwm or (0.,0.)
        rec=ep.advance(dict(action=why if pwm else "stop",reason=ctl.cause,left_pwm=left,right_pwm=right))
        errors.append(rec["cross_track_error_m"]*1000)
        if vis[0] and pwm:edges.append(min(xy[0,0],224.-xy[0,0]))
    s=ep.summary()
    return dict(success=s["success"],termination=s["termination"],coverage=s["route_coverage_fraction"],
                mean_mm=1000*s["mean_cross_track_error_m"],p95_mm=float(np.percentile(errors,95)),
                edge_q01=float(np.percentile(edges,1)) if edges else 0.,edge_min=min(edges,default=0.),time=s["simulated_seconds"])


def evaluate(job):
    idx,params,scenes,field,folder=job
    file=folder/f"trial_{idx:03d}.json"
    if file.exists():return
    rows={}
    for name,rev in [("stress0",1),("dev1",0),("dev2",0),("dev0",1),("dev2",1),("dev1",1),
                     ("dev0",0),("stress0",0),("stress1",1),("stress1",0),("stress2",0),("stress2",1)]:
        q=run_trial(scenes[name],rev,params,field);rows[name+("_rev" if rev else "_fwd")]=q
        if not q["success"]:break
    file.write_text(json.dumps(dict(params=params,trials=rows),indent=1))
    print(idx,sum(v["success"] for v in rows.values()),len(rows),flush=True)


def main(args):
    root=json.loads(args.dev.read_text());stress=json.loads(args.stress.read_text())
    scenes={("dev" if d is root else "stress")+str(i):d["dev"+str(i)] for d in (root,stress) for i in range(3)}
    rng=np.random.default_rng(269937)
    profiles=[]
    for i in range(args.count):
        lo=float(rng.uniform(.865,.937))
        hi=float(np.clip(lo+rng.uniform(.044,.081),.943,.992))
        margin=float(np.clip((.98-hi)*.75+.023+rng.uniform(-.009,.009),.012,.055))
        cold=float(rng.uniform(.57,.84))
        params=dict(look=round(float(rng.uniform(.080,.109)),3),speed=round(float(rng.uniform(.50,.72)),2),
            band=[round(lo,3),round(hi,3)],margin=round(margin,3),lead=round(float(rng.uniform(0,.12)),3),
            corner=dict(outside_m=round(float(rng.uniform(0,.006)),3),memory_s=.8,
                        starting_band=[round(cold,3),round(float(rng.uniform(max(cold+.06,.82),.94)),3)]))
        profiles.append(params)
    args.out.mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate,[(i,p,scenes,args.field,args.out) for i,p in enumerate(profiles)]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("dev","stress","field","out"):p.add_argument(key,type=Path)
    p.add_argument("--workers",type=int,default=6);p.add_argument("--count",type=int,default=56)
    main(p.parse_args())
