"""Exercise the source shipped to the Nano with actual PNG logging and an in-memory motor pipe."""
import argparse
import ast
import gzip
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
from field_recordings import ROOT, load, save


def check(archive):
    sys.path.insert(0, str(ROOT / "virtual_track"))
    from field_twin import initial_profile
    with tempfile.TemporaryDirectory() as name:
        temp = Path(name)
        with ZipFile(archive) as z:
            assert z.testzip() is None
            z.extractall(temp)
        kit = temp / "JETANK_Field"
        sys.path.insert(0, str(kit))
        for source in kit.glob("*.py"):
            ast.parse(source.read_text(encoding="utf-8"), feature_version=(3, 6))
        for nb in kit.glob("*.ipynb"):
            for cell in load(nb)["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), nb.name, "exec")
        import road_lab as lab
        from road_log import DriveLog
        from field_panel import FieldPanel
        from auto_track import MeasureControl
        from jetank_setup import reference
        spec = reference(kit)
        from field_recordings import sha
        for path, h in spec["file_sha256"].items():
            assert sha(kit / path) == h
        header = dict(mode="drive", run_id="software-fixture", capture_clips=True, session_split="unassigned")
        log = DriveLog(temp / "logs", header, [], lambda *_: None)
        log.clips.capture_all = True
        log.thread.start()
        ctl = object.__new__(FieldPanel)
        ctl.mode = "auto"
        ctl.candidate = (None, initial_profile())
        image_mode = (kit/"auto_candidate.json").is_file() and load(kit/"auto_candidate.json").get("control_space") == "image"
        if image_mode:
            info=load(kit/"auto_candidate.json")
            ctl.candidate = (None, dict(control_space="image",track_probability=info["track_probability"],**info["image_steering"]))
        ctl.manual = MeasureControl()
        ctl.engine = kit / "road_field_fp32.engine"
        ctl.model_reference = spec
        ctl.controller = SimpleNamespace(value="auto")
        ctl.speed = SimpleNamespace(value=.39)
        ctl.echo = SimpleNamespace(value=time.monotonic())
        ctl.started = ctl.echo.value - .05
        ctl.lock = threading.Lock()
        ctl.cancel = threading.Event()
        ctl._log = log
        ctl._motor_reader = ctl.stop_time = None
        ctl.closed = False
        ctl.loop = SimpleNamespace(add_callback=lambda *x: None)
        r, w = os.pipe()
        writer = os.fdopen(w, "wb", buffering=0)
        ctl.child = SimpleNamespace(stdin=writer, poll=lambda: None, wait=lambda timeout: 0)
        ctl._start_motors = lambda token: True
        ctl._finish_log = lambda reason, count, stage: log.finish(reason, run_frames=count, last_stage=stage)
        dark = np.full((224, 224, 3), 203, np.uint8)
        cv2.line(dark, (113, 223), (100, 50), (20, 20, 20), 9)
        blank = np.full_like(dark, 178)
        sequence = [dark, dark, dark, blank, dark, dark, dark]

        class Camera:
            def __init__(self): self.n = 0

            def read(self):
                if self.n == len(sequence):
                    ctl.cancel.set()
                    return blank, time.monotonic(), 99999999
                time.sleep(1. / 21)
                im = sequence[self.n]
                ctl.echo.value = time.monotonic()
                self.n += 1
                return im.copy(), time.monotonic() - .004, self.n * 47619048

            def close(self): pass

        class Runner:
            def predict(self, bgr):
                ink = cv2.resize(bgr[:, :, 0], (56, 56)) < 90
                self.mask = np.stack((~ink, ink, np.zeros_like(ink))).astype(np.float32)
                self.visibility_logits = np.ones(3), 1.
                return np.array([[112., 200.5], [112., 140.5], [112., 80.5]]), np.ones(3), 1.
        ctl._runner = Runner
        if image_mode:
            import onnxruntime as ort
            from field_panel import MaskRunner
            from image_follow import visible_path
            opt = ort.SessionOptions()
            opt.intra_op_num_threads = opt.inter_op_num_threads = 1
            session = ort.InferenceSession(str(kit/"auto_track.onnx"), opt, providers=["CPUExecutionProvider"])

            class OnnxRunner(MaskRunner):
                def __init__(self):
                    pass

                def raw(self, bgr):
                    x = (bgr[:,:,::-1].astype(np.float32)/255.-lab.MEAN)/lab.STD
                    mask, turn = session.run(None, {"image": np.ascontiguousarray(x.transpose(2,0,1)[None])})
                    self.turn = float(turn[0,0])
                    return mask[0]

            test_runner = OnnxRunner()
            with np.load(kit/"mask_reference.npz") as fixture:
                for bgr, logits, steering in zip(fixture["bgr"],fixture["logits"],fixture["steering"]):
                    np.testing.assert_allclose(test_runner.raw(bgr), logits, atol=.0003, rtol=.0003)
                    np.testing.assert_allclose(test_runner.turn, steering, atol=.0003)
                for bgr in fixture["bgr"]:
                    test_runner.predict(bgr)
                    if visible_path(bgr, test_runner.mask, [], ctl.candidate[1]["track_probability"], ctl.candidate[1].get("pigment_model"))[0]:
                        dark = bgr.copy()
                        break
                else:
                    raise ValueError("No visible model reference sample")
            sequence = [dark,dark,dark,blank,dark,dark,dark]
            ctl._runner = OnnxRunner
        try:
            with patch.object(lab, "Camera", Camera):
                ctl._run(True, ctl.cancel)
            raw = os.read(r, 8192).decode("ascii").splitlines()
        finally:
            os.close(r)
            if not writer.closed:
                writer.close()
            log.finish("fixture")
            log.thread.join(timeout=8)
        with gzip.open(log.path, "rt", encoding="utf8") as stream:
            records = [json.loads(l) for l in stream]
        errors = [r for r in records if r["kind"] == "error"]
        assert not errors, errors
        rows = [r for r in records if r["kind"] == "frame"]
        moving = [any(map(float, l.split()[1:3])) for l in raw]
        assert moving == [False, False, True, False, False, False, True], (moving, [r["control_cause"] for r in rows])
        assert [r["frame"] for r in rows] == list(range(1, 8))
        assert all(r["predict_end_mono_s"] <= r["control_end_mono_s"] for r in rows)
        with ZipFile(log.clips.path) as z:
            manifest = json.loads(z.read("manifest.json"))
            assert manifest["capture_all"] and manifest["dropped_frames"] == 0
            assert [r["frame"] for r in manifest["frames"]] == list(range(1, 8))
            from PIL import Image
            for item, bgr in zip(manifest["frames"], sequence):
                np.testing.assert_array_equal(np.array(Image.open(io.BytesIO(z.read(item["image"])))), bgr[:, :, ::-1])
        return dict(software_fixture=True, physical_motors=False, package_sha256=sha(archive), frames=len(rows),
                    moving=moving, raw_pngs=len(manifest["frames"]), queue_drops=manifest["dropped_frames"],
                    runtime_syntax="Python 3.6", notebook_code_compiles=True, actual_candidate_onnx=image_mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kit", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    result = check(a.kit)
    save(a.out, result)
    print(result)
