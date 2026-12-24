"""Prepare visible-cause v6 labels. Run with the same output folder as render_extra."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"virtual_track"), str(ROOT/"mobilenetv2_tools")]
import geometry
from jetank_ml.collision_audit import physical_sweep
from jetank_ml.common import contract, read_json, read_jsonl, write_json, write_jsonl
from jetank_ml.data import base_row, collision_label, save_manifest, validate
from jetank_ml.motion import candidates, names, Trace


def label(frame, manifest, spec, motions, traces):
    key = frame["id"]
    path = manifest.parent/"images"/(key+".jpg")
    row = base_row(path,manifest,key,key.rsplit("_",1)[0],"synthetic",spec,"pjt8_photo_response_v2")
    row.update(split=frame["split"],scenario=frame["domain"]+"_"+frame["case"],
               obstacle_types=sorted({o["shape"] for o in frame["objects"] if o["collidable"]}),
               obstacle_instances=[key+"/"+o["name"] for o in frame["obstacles"]],
               ego_state_source="synthetic_counterfactual")
    obs = frame["obstacles"]
    possible = [{"object_index":i} for i in range(len(obs))]
    for j, actions in enumerate(motions):
        variant = deepcopy(row)
        variant.update(id=key+f"/ego_{j}",motions=actions)
        audit = []
        for i, values in enumerate(actions):
            # Give the certified sweep every reachable solid, including occluded
            # objects. Hidden contacts are excluded, never converted into clear.
            physical = physical_sweep(frame["pose"],obs,spec,i,possible,geometry,traces[j][i])
            pixels = sum(obs[t["object_index"]]["pixels"] for t in physical["contacts"])
            status = physical["status"]
            value = None if status=="unresolved" else collision_label(status=="blocked",0,pixels,spec)
            variant["labels"]["collision"][i] = value
            variant["labels"]["collision_valid"][i] = value is not None
            audit.append(dict(name=names(spec)[i],motion=values,physical_sweep=physical,visible_cause_pixels=pixels))
        variant["annotation_audit"] = dict(collision_geometry=dict(candidates=audit),
                                            scene_truth_is_label_only=True,
                                            collision_label_source=spec["collision_label_source"])
        yield variant


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--groups",type=int,default=60)
    parser.add_argument("--approaches",type=int,default=30)
    parser.add_argument("--finishes",type=int,default=0)
    parser.add_argument("--passages",type=int,default=0)
    parser.add_argument("--merges",type=int,default=0)
    parser.add_argument("--entries",type=int,default=0)
    parser.add_argument("--corridors",type=int,default=0)
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--test-only",action="store_true")
    parser.add_argument("--file",default="dataset.jsonl")
    parser.add_argument("--wait",type=int,default=0,help="Maximum seconds to wait for concurrent render jobs")
    args=parser.parse_args()
    manifest=args.root.resolve()/args.file
    spec=contract(ROOT/"mobilenetv2_tools/configs/contract_motion_v6.json")
    motions=[candidates(spec,state).tolist() for state in spec["motion"]["label_states"]]
    traces=[[Trace(a,spec) for a in m] for m in motions]
    cache=manifest.parent/"labels"
    cache.mkdir(exist_ok=True)
    deadline=time.monotonic()+args.wait
    pending=[f"{domain}_{group:03d}" for group in range(args.start,args.start+args.groups) for domain in ("mat","course")]
    pending += [f"approach_{group:03d}" for group in range(args.start,args.start+args.approaches)]
    pending += [f"finish_{group:03d}" for group in range(args.start,args.start+args.finishes)]
    pending += [f"passage_{group:03d}" for group in range(args.start,args.start+args.passages)]
    pending += [f"corridor_{group:03d}" for group in range(args.start,args.start+args.corridors)]
    pending += [f"entry_{group:03d}" for group in range(args.start,args.start+args.entries)]
    pending += [f"merge_{group:03d}" for group in range(args.start,args.start+args.merges)]
    files=[]
    while pending:
        for name in pending.copy():
            raw=manifest.parent/(name+".json")
            if not raw.is_file():
                continue
            records=read_json(raw)
            assert records
            path=cache/(name+".jsonl")
            if not path.is_file():
                rows=[r for f in records for r in label(f,manifest,spec,motions,traces)]
                write_jsonl(path,rows)
            files.append(path)
            pending.remove(name)
            print("LABELED",name,len(records),"pending",len(pending),flush=True)
        if pending:
            if time.monotonic()>=deadline:
                raise RuntimeError(f"Missing groups {pending}")
            time.sleep(2)
    rows=[r for path in sorted(files) for r in read_jsonl(path)]
    if args.test_only:
        for row in rows:
            row["split"]="test"
    save_manifest(manifest,rows,spec,dict(method="first visible Blender hit per solid + physical_sweep",
                                         groups=args.groups,approaches=args.approaches,finishes=args.finishes,
                                         passages=args.passages,corridors=args.corridors,entries=args.entries,merges=args.merges,start=args.start,test_only=args.test_only,seed=7122810,task="collision"))
    print(validate(manifest,spec))


if __name__=="__main__":
    main()
