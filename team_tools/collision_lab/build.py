"""Build a movable, source-only runtime plus the two independent v6 sample sets."""
import argparse
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ML = ROOT / "mobilenetv2_tools"
sys.path.insert(0, str(ML))
from jetank_ml.common import contract, read_jsonl, resolve_image, write_json
from jetank_ml.data import save_manifest, validate

ML_MODULES = """__init__ common model team learning losses camera paths pixel_targets motion
data collision_audit workflow collection_report notebook preprocess artifacts controller"""
SIM_MODULES = """collect cycles_runtime line_assist course course_episode course_control course_probes course_view drive_obstacles rejoin bypass outcomes geometry renderer photo_scene camera_effects reference_map launch
evaluate_model model_bridge sim_core inference_worker road_failure_data drive_model"""
SETS = {"01_starter": "action_v6_20261116/prepared_bounded", "02_standard": "road_training_20261116/prepared"}


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def copy_road(lib):
    sys.path.insert(0, str(ROOT/"virtual_track"))
    try:
        from rejoin import FILES, PROFILE, profile_directory, verified_profile
        source = profile_directory()
        verified_profile(source)
        for name in ("drive.json", *FILES):
            copy(source/name, lib/"virtual_track"/PROFILE/name)
    finally:
        sys.path.pop(0)


def build(dest):
    dest.mkdir(parents=True, exist_ok=False)
    lib = dest / "support"
    copy_road(lib)
    for name in ("lab.py", "paired.py", "panel.py", "replay.py", "start.py", "requirements.txt", "사용안내.md", "검증결과.md"):
        copy(HERE / name, lib / name)
    copy(HERE / "Collision_Lab.ipynb", dest / "Collision_Lab.ipynb")
    (dest/"시작.cmd").write_bytes((HERE/"시작.cmd").read_text(encoding="ascii").replace("\n","\r\n").encode("ascii"))
    for folder, modules in (("mobilenetv2_tools/jetank_ml", ML_MODULES), ("virtual_track", SIM_MODULES)):
        for mod in modules.split():
            path = Path(folder) / (mod + ".py")
            copy(ROOT / path, lib / path)
    for path in ("mobilenetv2_tools/templates/collection_report.html",
                 "mobilenetv2_tools/configs/contract_motion_v6.json",
                 "team_tools/reference/release.json", "team_tools/reference/shared_backbone_v6.pt",
                 "baseline_training/contract.py", "virtual_track/config.json",
                 "virtual_track/calibration/reference_analysis.json"):
        copy(ROOT / path, lib / path)
    shutil.copytree(ROOT / "virtual_track/assets", lib / "virtual_track/assets")
    spec = contract(ML / "configs/contract_motion_v6.json")
    for key, source in SETS.items():
        manifest = ML / "runs" / source / "dataset.jsonl"
        validate(manifest, spec)
        rows = read_jsonl(manifest)
        out = lib / "data" / key
        for row in rows:
            src = resolve_image(manifest, row)
            path = "images/" + row["image_sha256"][:24] + src.suffix
            if not (out / path).exists():
                copy(src, out / path)
            row["image"] = path
        save_manifest(out / "dataset.jsonl", rows, spec, {"original": source})
        validate(out / "dataset.jsonl", spec)
        print(key, len(rows), "rows")
    write_json(lib / "sources.json", SETS)
    from paired import inspect_archive
    source = ROOT.parent / "collision_free_dataset.zip"
    if source.exists():
        info, _ = inspect_archive(source, verify_pixels=True)
        print("paired",info)
        copy(source, lib/"paired"/source.name)
        write_json(lib/"paired"/"collision_free_dataset.json",info)


def package(dest):
    archive = dest.with_suffix(".zip")
    with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(dest.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(dest.parent))
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt archive")
    print(archive, archive.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()
    build(args.destination)
    if args.zip:
        package(args.destination)
