"""Check paired evaluation inputs and build a portable, motion-level comparison."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def compare_motions(dirs, name, out):
    keys=["id","sha","scenario","speed","turn","ego","omega","motion","truth"]
    batches=[]
    for folder in dirs:
        with (folder/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
            batch=list(csv.DictReader(f))
        assert batch and (name=="unseen" or len(batch)==(2713 if name=="standard" else 7999))
        if batches:
            assert len(batch)==len(batches[0])
        batches.append(batch)
    cats=["original","first","second"][:len(dirs)]
    with (out/(name+"_paired.csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(keys+[cat+"_"+col for cat in cats for col in ("permit","clear","blocked","unknown")])
        for group in zip(*batches):
            assert all(len({row[k] for row in group})==1 for k in keys)
            w.writerow([group[0][k] for k in keys]+[row[col] for row in group for col in ("permit","clear","blocked","unknown")])
    scores=[read(d/(name+".json")) for d in dirs]
    detail={}
    for label,metric in ((1,"miss"),(0,"refused")):
        by_photo=defaultdict(lambda:np.zeros(len(dirs)+1,dtype=np.int64))
        for group in zip(*batches):
            if int(group[0]["truth"])==label:
                by_photo[group[0]["sha"]]+=np.asarray([1]+[int((row["permit"]=="True")==bool(label)) for row in group])
        values=np.array(list(by_photo.values()))
        total=values.sum(axis=0)
        for idx,score in enumerate(scores):
            assert total[idx+1]==score["all"][metric]
            assert total[0]==score["all"]["danger" if label else "ok"]
        # Same images may contribute several correlated motions. Paired
        # bootstrap resamples photos, never single rows within a photo.
        rng=np.random.default_rng(7122810)
        samples=values[rng.integers(0,len(values),size=(10000,len(values)))].sum(axis=1)
        delta=(samples[:,-1]-samples[:,1])*100/samples[:,0]
        detail[metric]=dict(images=len(values),fewer=int((values[:,-1]<values[:,1]).sum()),
            more=int((values[:,-1]>values[:,1]).sum()),ci95_pp=np.quantile(delta,[.025,.975]).tolist(),
            delta_pp=float((total[-1]-total[1])*100/total[0]))
    return dict(scores=scores,paired=detail)


def compare_drives(dirs, cases=("full90","full91","straight","left","gap","narrow","wall","mat91","mat376231")):
    result={}
    for key in cases:
        variants=[]
        for folder in dirs:
            path=folder/key
            options=read(path/"options.json")
            for ignore in ("model","output","probe_set"):
                options.pop(ignore)
            scene=read(path/"episode_000_on_track/scene.json")
            config=read(path/"episode_000_on_track/config.json")
            if not variants:
                expected=(options,scene,config)
            assert (options,scene,config)==expected,key
            summary=read(path/"summary.json")["results"][0]
            with (path/"episode_000_on_track/trajectory.jsonl").open(encoding="utf8") as f:
                rows=[json.loads(line) for line in f]
            assert len(rows)==summary["steps"] and summary["termination"]==rows[-1]["termination"]
            record={k:summary.get(k) for k in ("seed","termination","contacts","distance_m","simulated_seconds",
                "success","steps","front_gap_m","final_stop_reason","collision","net_progress_m")}
            record["stops"]=sum(r["command"]["action"]=="stop" for r in rows)
            variants.append(record)
        result[key]=variants
    return result


def compare_probes(dirs,out):
    data=[read(d/"probes.json") for d in dirs[1:]]
    assert all(len(x)==86 for x in data)
    records=[]
    for group in zip(*data):
        row=group[0]
        keys=["seed","kind","shape","tone","hit","image","allow"]
        assert all(len({r[k] for r in group})==1 for k in keys)
        records.append({**{k:row[k] for k in keys[:-2]},"original":row["allow"],
                      **dict(zip(["first","second"],[r["new_allow"] for r in group]))})
    with (out/"probes.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    def count(k):
        pairs=defaultdict(dict)
        for r in records:
            if r["kind"] in ("flat","solid"):
                pairs[r["seed"],r["tone"],r["shape"]][r["kind"]]=r[k]
        assert len(pairs)==40
        return dict(pairs=sum(v["flat"] and not v["solid"] for v in pairs.values()),
                    allowed={kind:sum(r[k] for r in records if r["kind"]==kind)
                            for kind in sorted({r["kind"] for r in records})})
    return [count(k) for k in ["original","first","second"][:len(dirs)]]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("folders",nargs="+",type=Path)
    p.add_argument("--unseen",type=Path)
    p.add_argument("--images-only",action="store_true")
    args=p.parse_args()
    dirs=args.folders
    assert len(dirs) in (2,3)
    out=dirs[-1]/"paired"
    out.mkdir(exist_ok=True)
    stats={name:compare_motions(dirs,name,out) for name in ("standard","fresh")}
    if args.unseen:
        stats["unseen"]=compare_motions([args.unseen/d.name for d in dirs],"unseen",out)
    stats["probes"]=compare_probes(dirs,out)
    if not args.images_only:
        stats["drives"]=compare_drives(dirs)
    for name in ("standard","fresh"):
        print(name,stats[name]["paired"])
    (out/"comparison.json").write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    main()
