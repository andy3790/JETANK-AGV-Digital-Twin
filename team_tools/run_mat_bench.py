"""Run the motor-isolated Jetson benchmark matrix from one staging directory (Python 3.6)."""
import argparse
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


def digest(file):
    h=hashlib.sha256()
    with file.open("rb") as source:
        for chunk in iter(lambda: source.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()


def complete_measurement(result, spec, soak, widgets, frame_count=1444):
    cycles = result.get("cycles", [])
    if result.get("model") != spec["model_sha256"] or result.get("controller") != spec["controller_sha256"]:
        return False
    if not result.get("actual_jetson") or result.get("physical_motors") is not False or not result.get("pooled_ms"):
        return False
    if widgets and not result.get("widget_updates_received"):
        return False
    if soak:
        if len(cycles) != 1 or cycles[0].get("active_s", 0) < 900:
            return False
    elif len(cycles) != 3 or any(row.get("frames") != frame_count for row in cycles):
        return False
    for row in cycles:
        frames = row.get("frames", 0)
        recorded = sum(part.get("frames", 0) for part in row.get("archives", []))
        if frames <= 0 or not row.get("recording_complete") or row.get("acknowledged_frames") != frames or recorded != frames:
            return False
    return True


def store(path, result):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(result), encoding="utf8")
    os.replace(str(pending), str(path))


def main(folder):
    import fcntl
    folder=folder.resolve()
    manifest = folder/"benchmark_inputs.json"
    plan=json.loads(manifest.read_text(encoding="utf8"))
    signature = digest(manifest)
    notebook=all(find_spec(n) for n in ("jupyter_client","ipywidgets","ipykernel"))
    if plan.get("require_notebook") and not notebook:
        raise RuntimeError("The frozen matrix requires the deployment notebook environment")
    with (folder/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name,value in plan["files"].items():
            if Path(name).name!=name or digest(folder/name)!=value:
                raise ValueError("Input verification failed for "+name)
        jobs=[(n,["--cycles","3"]) for n in plan["models"]]+[(plan["winner"],["--seconds","900"])]
        summaries={}
        for name,options in jobs:
            tag=name if options[0]=="--cycles" else name+"_soak"
            working=folder/("kit_"+name)
            working.mkdir(exist_ok=True)
            with ZipFile(str(folder/(name+".zip"))) as archive:
                for member in archive.namelist():
                    bits=Path(member).parts
                    if len(bits)!=2 or bits[0]!="JETANK_Drive" or bits[1] in ("..","."):
                        raise ValueError("Unexpected kit member")
                archive.extractall(str(working))
            kit=working/"JETANK_Drive"
            spec=json.loads((kit/"drive.json").read_text(encoding="utf8"))
            output=folder/("bench_"+tag+".json")
            previous = json.loads(output.read_text(encoding="utf8")) if output.is_file() else {}
            soak = options[0] == "--seconds"
            cached = (previous.get("measurement_inputs_sha256") == signature
                      and complete_measurement(previous, spec, soak, notebook, plan.get("frame_count",1444)))
            if cached:
                summaries[tag] = "complete"
            else:
                entry = "mat_notebook_bench.py" if notebook else "benchmark_mat_drive.py"
                cmd = [sys.executable, "-B", "-u", str(folder/entry), str(folder), str(kit), tag] + options
                with (folder/("bench_"+tag+".log")).open("ab") as log:
                    code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
                summaries[tag] = "exit_"+str(code) if code else "incomplete_measurement"
                if code == 0 and output.is_file():
                    measured = json.loads(output.read_text(encoding="utf8"))
                    if complete_measurement(measured, spec, soak, notebook, plan.get("frame_count",1444)):
                        measured["measurement_inputs_sha256"] = signature
                        store(output, measured)
                        summaries[tag] = "complete"
            store(folder/"bench_matrix.json", summaries)
        if any(s!="complete" for s in summaries.values()):
            raise RuntimeError("See individual replay logs")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    main(parser.parse_args().folder)
