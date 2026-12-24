"""Append only newly rendered development-failure training sessions to an existing frozen split."""
import argparse
import json
from pathlib import Path
from round4_data import SPEC, annotate_files
from jetank_ml.common import file_hash
from jetank_ml.data import save_manifest


def main(data, previous, out):
    files = sorted(data.glob("center*/session.json"))
    if len(files) != 30:
        raise ValueError(f"Expected 30 complete sessions, found {len(files)}")
    fresh = annotate_files(data, data/"center_train.jsonl", files, {})
    if len(fresh) != 480 or {r["split"] for r in fresh} != {"train"}:
        raise ValueError("The supplement must contain exactly 480 training images")
    save_manifest(data/"center_train.jsonl", fresh, SPEC, {"frames":480, "seed_start":1543000, "seed_step":37})
    with previous.open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    hashes = {r["image_sha256"] for r in rows}
    sessions = {r["session_id"] for r in rows}
    if hashes & {r["image_sha256"] for r in fresh} or sessions & {r["session_id"] for r in fresh}:
        raise ValueError("Duplicate image or session")
    for r in rows:
        r["image"] = str((previous.parent/r["image"]).resolve())
    for r in fresh:
        r["image"] = str((data/r["image"]).resolve())
        r.update(corpus="round4",center_focus=True)
        r["labels"]["collision"] = [None]*len(r["motions"])
        r["labels"]["collision_valid"] = [False]*len(r["motions"])
    save_manifest(out, rows+fresh, SPEC, {"parent_sha256":file_hash(previous), "supplement_sha256":file_hash(data/"center_train.jsonl"), "supplement_frames":len(fresh)})
    print(f"Added {len(fresh)} train frames to {len(rows)} existing frames",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","previous","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    main(a.data,a.previous,a.out)
