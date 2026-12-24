"""Fixed-session CUDA road evaluation, including the two image borders and fully absent near points."""
import argparse
import math
from pathlib import Path
import torch
from round4_train import groups,summarize,unique_frames,SPEC
from jetank_ml.learning import infer_dataset
from jetank_ml.model import load_checkpoint
from jetank_ml.common import file_hash,write_json


def evaluate(manifest,split,path):
    ds=unique_frames(manifest,SPEC,split)
    rows=ds.rows
    model,_=load_checkpoint(path,SPEC)
    metrics={}
    for corpus in dict.fromkeys(r["corpus"] for r in rows):
        ds.rows=[r for r in rows if r["corpus"]==corpus]
        _,xy,wp,rd=infer_dataset(model,ds,"cuda",32)
        yes=math.log(.60/.40)
        gate=(wp[:,0]>=yes)&(rd[:,0]>=yes)
        sets=groups(ds.rows)
        if corpus=="edge":
            sets["visible_within_14px"]=[i for i,r in enumerate(ds.rows) if r["scenario"] in ("outermost","fringe") and r["condition"]=="normal"]
            sets["beyond_border"]=[i for i,r in enumerate(ds.rows) if r["scenario"] in ("just_hidden","outside") and r["condition"]=="normal"]
        for tag,idx in sets.items():
            metrics[tag]=summarize([ds.rows[i] for i in idx],xy[idx],gate[idx],wp[idx]>=yes,rd[idx,0]>=yes)
    return dict(device=torch.cuda.get_device_name(),checkpoint_sha256=file_hash(path),split=split,metrics=metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("out",type=Path)
    p.add_argument("cases",nargs="+",help="name=checkpoint");p.add_argument("--split",choices=["val","test"],required=True)
    args=p.parse_args();torch.set_num_threads(2)
    results={}
    for item in args.cases:
        name,path=item.split("=",1);results[name]=evaluate(args.manifest,args.split,Path(path))
        print(name,results[name]["metrics"]["visible_within_14px"]["false_hold"],flush=True)
    write_json(args.out,results)
