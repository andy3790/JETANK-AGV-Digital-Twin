"""Portable-package preflight using standard Python; optional Torch inspection."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()


def check(root=ROOT,with_torch=False):
    root=Path(root).resolve()
    read=lambda p:json.loads(p.read_text(encoding="utf-8-sig"))
    lock=read(root/"team_tools/reference/release.json")
    spec=read(root/lock["contract_file"])
    contract_hash=hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    if contract_hash!=lock["contract_hash"] or sha(root/lock["backbone_file"])!=lock["backbone_file_sha256"]:
        raise ValueError("Reference release fingerprint mismatch")
    pointer=read(root/"mobilenetv2_tools/data/latest_collection.json")
    manifest=root/"mobilenetv2_tools"/pointer["manifest"]
    meta=read(manifest.with_suffix(".meta.json"))
    if meta["manifest_sha256"]!=sha(manifest) or meta["contract_hash"]!=contract_hash:
        raise ValueError("Starter dataset fingerprint mismatch")
    rows=[json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    images={};sessions={}
    for r in rows:
        image=(manifest.parent/r["image"]).resolve()
        if not image.is_relative_to(root):raise ValueError("Dataset refers outside package")
        if image not in images:
            if sha(image)!=r["image_sha256"]:raise ValueError("Image fingerprint mismatch")
            images[image]=r["split"]
        if images[image]!=r["split"] or sessions.setdefault(r["session_id"],r["split"])!=r["split"]:
            raise ValueError("Dataset split leakage")
    for name in ("mat_albedo.png","carpet_albedo.png","mat_semantic.png","mat_relief.png","reference_paths.json"):
        if not (root/"virtual_track/assets"/name).is_file():raise FileNotFoundError(name)
    if with_torch:
        sys.path.insert(0,str(root/"mobilenetv2_tools"))
        from jetank_ml.team import load_reference
        load_reference(root/"team_tools/reference/release.json")
    return {"passed":True,"root":str(root),"unique_images":len(images),"condition_rows":len(rows),
            "backbone_hash":lock["backbone_hash"],"contract_hash":contract_hash,
            "dependencies":{n:bool(importlib.util.find_spec(n)) for n in ("torch","numpy","PIL","onnxruntime","jupyterlab")}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--torch",action="store_true")
    print(json.dumps(check(with_torch=p.parse_args().torch),ensure_ascii=False,indent=2))
