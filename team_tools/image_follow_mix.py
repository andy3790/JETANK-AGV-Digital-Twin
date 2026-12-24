"""Combine two validation candidates' steering previews while running their shared mask encoder once."""
import argparse
from pathlib import Path
import shutil
import tempfile
import torch
from torch import nn
from train_image_follow import ImageRoad, TurnPreview, export
from image_follow_data import OUTPUT, EDGE
from field_recordings import load,save,sha


class MixedPreview(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.guide=TurnPreview()
        self.arc=TurnPreview()
        self.weight=weight

    def forward(self, grid):
        return self.guide(grid)*(1-self.weight)+self.arc(grid)*self.weight


def combine(root, guide, arc, out, weight):
    if out.exists() or not 0 < weight < 1:
        raise ValueError("Use a new folder and an interior mixture weight")
    a,b=[load(q/"auto_candidate.json") for q in (guide,arc)]
    if a["dataset_sha256"]!=b["dataset_sha256"]:
        raise ValueError("Different training splits")
    parents=[torch.load(f/"road_following_auto.pt",map_location="cpu",weights_only=True) for f in (guide,arc)]
    base=EDGE/"models/road_following.pt"
    if any(p["backbone_sha256"]!=sha(base) for p in parents):
        raise ValueError("Different backbones")
    model=ImageRoad(torch.load(base,map_location="cpu",weights_only=False))
    model.load_state_dict(parents[0]["model_state"])
    if not all(torch.equal(val,parents[1]["model_state"][k]) for k,val in parents[0]["model_state"].items() if not k.startswith("preview.")):
        raise ValueError("Different encoders or mask decoders")
    model.preview=MixedPreview(weight)
    for net,p in zip((model.preview.guide,model.preview.arc),parents):
        net.load_state_dict({k[8:]:v for k,v in p["model_state"].items() if k.startswith("preview.")})
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"candidate"
        stage.mkdir()
        parity=export(model,root,load(root/"dataset.json")["rows"],stage)
        torch.save(dict(architecture="ImageRoad-mixed-v1",arc_weight=weight,model_state=model.state_dict(),backbone_sha256=sha(base)),stage/"road_following_auto.pt")
        shutil.copyfile(arc/"field_profile.json",stage/"field_profile.json")
        b.update(onnx_max_abs=parity,sha256={n:sha(stage/n) for n in b["sha256"]})
        save(stage/"auto_candidate.json",b)
        save(stage/"training_results.json",dict(arc_weight=weight,parents=[a["sha256"]["road_following_auto.pt"],sha(arc/"road_following_auto.pt")],
             guide=load(guide/"training_results.json"),arc=load(arc/"training_results.json")))
        stage.rename(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--weight",type=float,default=.38)
    a=p.parse_args()
    torch.set_num_threads(2)
    combine(OUTPUT/"dataset",OUTPUT/"candidate",OUTPUT/"candidate_arc",a.out,a.weight)
