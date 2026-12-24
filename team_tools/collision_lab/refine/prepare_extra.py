"""Install a new generated bundle with no overlap with known comparison photos."""
from pathlib import Path
import argparse
import json
import shutil


def hashes(path):
    with path.open(encoding="utf8") as f:
        return {json.loads(line)["image_sha256"] for line in f}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("manifest",type=Path)
    parser.add_argument("support",type=Path)
    parser.add_argument("comparison_manifest",type=Path)
    args=parser.parse_args()
    data=args.support/"data"
    new=hashes(args.manifest)
    for other in (args.comparison_manifest, data/"01_starter/dataset.jsonl", data/"02_standard/dataset.jsonl"):
        if new & hashes(other):
            raise ValueError(f"Image overlap with {other}")
    extra=data/"extra_02768182"
    folder=extra/"capture/prepared"
    folder.mkdir(parents=True)
    shutil.copytree(args.manifest.parent/"images",folder/"images")
    for suffix in (".jsonl",".meta.json"):
        shutil.copyfile(args.manifest.with_suffix(suffix),folder/("dataset"+suffix))
    (extra/"ready.json").write_text(json.dumps(dict(seed=7122810,count=len(new))),encoding="utf8")


if __name__=="__main__":
    main()
