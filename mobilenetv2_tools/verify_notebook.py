"""Execute the actual notebook against existing images, without starting Blender."""
import os
import faulthandler
from pathlib import Path
import sys
import time

from open_notebook import notebook_environment, RUNTIME
from jetank_ml.common import ROOT, contract, file_hash, read_json, read_jsonl, resolve_image, write_json
from jetank_ml.workflow import prepare_dataset, unique_run


def main():
    started = time.perf_counter()
    faulthandler.dump_traceback_later(90, repeat=True)
    print("Preparing notebook environment...", flush=True)
    os.environ.update(notebook_environment())
    sys.path.insert(0, str(RUNTIME))
    import nbformat
    from nbclient import NotebookClient
    import jupyterlab
    import ipykernel

    # Existing simulator captures are read-only; test the real adapter and splitter.
    manifests = [ROOT / "data" / name for name in (
        "photo_v2_outer_split.jsonl", "real_collision_unlabeled.jsonl", "real_road_unlabeled.jsonl")]
    hashes = {str(resolve_image(p, r)): file_hash(resolve_image(p, r)) for p in manifests for r in read_jsonl(p)}
    print("Converting and splitting existing simulator captures...", flush=True)
    prepared = prepare_dataset(ROOT.parent / "virtual_track/datasets/jetank_photo_v2_80",
                               unique_run("notebook_data_check"), contract())
    source = ROOT / "notebooks/Jetank_Training.ipynb"
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    code_cells = sum(c.cell_type == "code" for c in notebook.cells)
    # Append checks to the executed copy only; the user-facing notebook stays clean.
    notebook.cells.append(nbformat.v4.new_code_cell(
        "from jetank_ml.common import file_hash, write_json\n"
        "before = {str(p): file_hash(p) for p in session.directory.rglob('*.pt')}\n"
        "again = session.export()\n"
        "assert again == exported\n"
        "assert all(file_hash(p) == h for p, h in before.items())\n"
        "assert exported['onnx_parity']['passed']\n"
        "assert exported['validation_image_parity']['passed']\n"
        "write_json(ROOT / 'reports/notebook_kernel_result.json', {\n"
        "    'directory': str(session.directory), 'export': exported,\n"
        "    'repeat_export_reused_without_retraining': True,\n"
        "    'mode': session.mode, 'device': session.device})\n"))
    print("Executing the notebook with a Jupyter kernel...", flush=True)
    executed = NotebookClient(notebook, timeout=600, startup_timeout=45, kernel_name="jetank",
                              resources={"metadata": {"path": str(ROOT)}}, allow_errors=False).execute()
    target = ROOT / "reports/Jetank_Training.executed.ipynb"
    nbformat.write(executed, target)
    errors = [o for c in executed.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
    unchanged = all(file_hash(p) == h for p, h in hashes.items())
    result = {"passed": not errors and unchanged, "notebook_code_cells_executed": code_cells,
              "executed_copy": str(target), "elapsed_seconds": round(time.perf_counter() - started, 3),
              "environment": {"python": sys.version.split()[0], "jupyterlab": jupyterlab.__version__,
                              "ipykernel": ipykernel.__version__},
              "dataset_prepare": {"source_frames": prepared["source_frames"], "selected_images": prepared["audit"]["rows"],
                                  "manifest": prepared["manifest"], "training_allowed": prepared["training_allowed"]},
              "original_images_checked": len(hashes), "original_images_unchanged": unchanged,
              "kernel": read_json(ROOT / "reports/notebook_kernel_result.json"),
              "not_tested": ["new Blender rendering", "browser UI interaction", "CUDA training", "Jetank TensorRT and motors"]}
    write_json(ROOT / "reports/notebook_verification.json", result)
    faulthandler.cancel_dump_traceback_later()
    print("Notebook passed=%s; elapsed %.3fs; %s" % (result["passed"], result["elapsed_seconds"],
                                                   ROOT / "reports/notebook_verification.json"))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
