"""Build the new session-disjoint edge manifest, preserving existing image/split/label records."""
import argparse
from collections import Counter
import json
from pathlib import Path
from round4_data import SPEC,annotate_files
from jetank_ml.common import file_hash
from jetank_ml.data import metadata,save_manifest


def main(data,parent,out,feedback=False):
    files=sorted(data.glob("burst*/session.json" if feedback else "edge*/session.json"))
    sessions=30 if feedback else 64
    if len(files)!=sessions:raise ValueError(f"Incomplete render: {len(files)} of {sessions} sessions")
    fresh=annotate_files(data,data/"edges.jsonl",files,{})
    by_id={r["image_id"]:r for f in files for r in json.loads(f.read_text())["rows"]}
    for r in fresh:
        m=by_id[Path(r["image"]).parent.name+"_"+Path(r["image"]).stem]
        r.update(edge_side=m["side"],intended_u=m["intended_u"],corpus="edge",edge_feedback=feedback)
    counts=Counter(r["split"] for r in fresh)
    expected={"train":384,"val":48,"test":48} if feedback else {"train":1344,"val":224,"test":224}
    assert counts==expected and len(by_id)==len(fresh)
    save_manifest(data/"edges.jsonl",fresh,SPEC,dict(seed_first=3370000 if feedback else 2699000,seed_stride=71 if feedback else 53,counts=dict(counts),sessions=sessions))
    metadata(parent,SPEC)
    old=[json.loads(line) for line in parent.open(encoding="utf8")]
    assert not {r["session_id"] for r in old}&{r["session_id"] for r in fresh}
    assert len({r["image_sha256"] for r in fresh+old})==len(fresh)+len(old)
    for r in old:r["image"]=str((parent.parent/r["image"]).resolve())
    for r in fresh:
        r["image"]=str((data/r["image"]).resolve())
        r["labels"]["collision"]=[None]*len(r["motions"])
        r["labels"]["collision_valid"]=[False]*len(r["motions"])
    save_manifest(out,old+fresh,SPEC,dict(parent=file_hash(parent),fresh=file_hash(data/"edges.jsonl"),counts=dict(counts)))
    print("new and combined",dict(counts),len(old)+len(fresh),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("data","parent","out"):p.add_argument(k,type=Path)
    p.add_argument("--feedback",action="store_true")
    a=p.parse_args();main(a.data,a.parent,a.out,a.feedback)
