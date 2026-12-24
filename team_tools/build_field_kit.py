"""Build a separate Jetson kit for one-time calibration and, once trained, automatic driving."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED
from field_recordings import ROOT, load, save, sha

RUNTIME = ROOT / "team_tools/jetson_upload"
CAPTURE = "01_Field_Calibration.ipynb"
AUTOMATIC = "02_Auto_Drive.ipynb"


def notebook(path, title, intro, code):
    def cell(kind, s):
        r = {"cell_type": kind, "metadata": {}, "source": s.splitlines(keepends=True)}
        if kind == "code":
            r.update(outputs=[], execution_count=None)
        return r
    save(path, dict(nbformat=4, nbformat_minor=4, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
                   cells=[cell("markdown", "# " + title + "\n\n" + intro), cell("code", code)]))


def build(base, out, candidate=None):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=str(out.parent)) as tmp:
        kit = Path(tmp) / "JETANK_Field"
        kit.mkdir()
        spec = load(base / "road_field_fp32.reference.json")
        for f, h in spec["file_sha256"].items():
            if sha(base / f) != h:
                raise ValueError("Base kit hash mismatch: " + f)
        old = ("edge_geometry.npz", "road_core.onnx", "road_policy.zip", "road_log.py", "road_control.py")
        changed = ("road_lab.py", "road_clips.py", "jetank_setup.py", "edge_runtime.py", "auto_track.py", "field_panel.py")
        image_mode = candidate is not None and load(candidate / "auto_candidate.json").get("control_space") == "image"
        if image_mode:
            if sha(RUNTIME / "image_follow.py") != load(candidate / "auto_candidate.json").get("controller_sha256"):
                raise ValueError("The selected image controller differs from the source being packaged")
            old = ("road_policy.zip", "road_log.py", "road_control.py")
            changed += ("image_follow.py",)
        for name in old:
            shutil.copyfile(base / name, kit / name)
        for name in changed:
            shutil.copyfile(RUNTIME / name, kit / name)
        spec.pop("junction", None)
        spec["file_sha256"] = {n: sha(kit / n) for n in old + changed}
        spec["field_auto"] = {"version": 1, "capture": "continuous", "candidate_available": candidate is not None,
                            "baseline_onnx": spec["onnx_sha256"]}
        if candidate is not None:
            info = load(candidate / "auto_candidate.json")
            for name in ("auto_candidate.json", "auto_track.onnx", "mask_reference.npz", "field_profile.json"):
                if name != "auto_candidate.json" and sha(candidate / name) != info["sha256"][name]:
                    raise ValueError("Candidate hash mismatch")
                shutil.copyfile(candidate / name, kit / name)
                spec["file_sha256"][name] = sha(kit / name)
            spec["field_auto"]["candidate_sha256"] = info["sha256"]["auto_track.onnx"]
        save(kit / "road_field_fp32.reference.json", spec)
        setup = """from pathlib import Path
import sys
from IPython.display import display
if 'panel' in globals():
    panel.close()
folder = Path.cwd().resolve()
if not (folder / 'road_core.onnx').is_file():
    raise RuntimeError('압축을 풀고 JETANK_Field 폴더 안에서 노트북을 여세요.')
for mod in ('field_panel','road_lab','road_control','jetank_setup','auto_track','road_clips','road_log','edge_runtime','image_follow','jetank_road_policy'):
    if mod in sys.modules and folder not in Path(sys.modules[mod].__file__).resolve().parents:
        raise RuntimeError('다른 업로드 폴더의 커널입니다. 커널을 재시작하세요.')
sys.path.insert(0, str(folder))
from jetank_setup import prepare_engine
from road_lab import initialize_pose
from field_panel import FieldPanel, prepare_candidate
"""
        if image_mode:
            setup = setup.replace("road_core.onnx", "auto_track.onnx")
            notebook(kit / AUTOMATIC, "최초 매트 자동 주행", "셀을 실행하고 자동 주행을 한 번 누르세요. 길이 보이면 출발하고 길을 잃으면 정지합니다. 다시 트랙에 놓으면 재출발합니다. 정지 버튼은 자동 주행을 해제합니다. 원본 영상과 로그는 logs 폴더에 저장됩니다.",
                     setup + "candidate = prepare_candidate(folder)\ninitialize_pose()\npanel = FieldPanel(candidate[0], 'auto', candidate)\ndisplay(panel.view)")
        else:
            notebook(kit / CAPTURE, "최초 매트 실측", "휴대폰 촬영을 시작한 뒤 실행하세요. 팔과 카메라가 촬영 자세로 이동합니다. 보정 기록 시작 후 버튼 하나당 짧은 동작 한 번을 기록합니다. 동작 사이에는 1초 이상 정지하세요. 주행 원본과 로그는 logs 폴더에 저장됩니다.",
                 setup + "engine = prepare_engine(folder)\ninitialize_pose()\npanel = FieldPanel(engine, 'measure')\ndisplay(panel.view)")
            notebook(kit / AUTOMATIC, "최초 매트 자동 주행", "학습된 후보를 포함한 배포본에서 사용합니다. 자동 주행을 한 번 누르면 트랙을 놓치거나 다시 찾을 때 정지와 출발을 자동으로 처리합니다. 정지 버튼은 세션을 종료합니다.",
                 setup + "if not (folder/'auto_candidate.json').is_file():\n    print('이 배포본은 실측 촬영용입니다. 01_Field_Calibration.ipynb에서 보정 주행을 기록하세요.')\nelse:\n    candidate = prepare_candidate(folder)\n    engine = prepare_engine(folder)\n    initialize_pose()\n    panel = FieldPanel(engine, 'auto', candidate)\n    display(panel.view)")
            shutil.copyfile(ROOT / "team_tools/FIELD_CAPTURE.md", kit / "촬영안내.md")
        archive = Path(tmp) / "kit.zip"
        with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=4) as z:
            for f in sorted(kit.iterdir()):
                z.write(f, "JETANK_Field/" + f.name)
        with ZipFile(archive) as z:
            if z.testzip():
                raise ValueError("Zip CRC failed")
        archive.replace(out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base_upload", type=Path)
    p.add_argument("zip", type=Path)
    p.add_argument("--candidate", type=Path)
    args = p.parse_args()
    print(build(args.base_upload, args.zip, args.candidate))
