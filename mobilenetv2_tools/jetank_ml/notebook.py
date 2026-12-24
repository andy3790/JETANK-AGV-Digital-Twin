"""Notebook-friendly calls; model, loss, preprocessing and export stay in core tools."""
import html
import json
from pathlib import Path

from .common import ROOT, contract, pixel_waypoints, digest, file_hash, read_json, read_jsonl, resolve_image, write_json
from .workflow import local_path, readiness, unique_run


def resolve_manifest(value):
    if str(value) == "latest":
        pointer = ROOT / "data/latest_collection.json"
        value = read_json(pointer)["manifest"] if pointer.exists() else "data/photo_v2_outer_split.jsonl"
    return local_path(value)


def resolve_contract(manifest, value="auto"):
    if value == "auto" or value is None:
        from .data import dataset_contract
        return dataset_contract(manifest)
    return contract(local_path(value))


def show_readiness(report):
    from IPython.display import HTML, display
    rows = []
    for split, values in report["splits"].items():
        counts = values["collision"]
        rows.append([split, values["images"], values.get("unique_images",values["images"]), values["sessions"], counts["clear"],
                     counts["blocked"], counts["unknown"], values["waypoint_coordinates"]])
    headers = ["split", "항목", "원본 사진", "세션", "clear", "blocked", "unknown", "유효 목표점"]
    table = "<table><tr>" + "".join("<th>" + h + "</th>" for h in headers) + "</tr>"
    table += "".join("<tr>" + "".join("<td>" + html.escape(str(v)) + "</td>" for v in row) + "</tr>" for row in rows)
    display(HTML(table + "</table>"))
    print("최소 본 학습 조건:", "충족" if report["training_allowed"] else "미충족")
    if report.get("road_training_allowed") and not report["training_allowed"]:
        print("도로 헤드는 MODE='road'로 단독 학습할 수 있습니다. 충돌/전체 학습은 부족한 라벨을 먼저 보강하세요.")
    for note in report["blockers"] + report["next_actions"]:
        print("•", note)


def show_examples(manifest, count=8):
    from IPython.display import display
    from PIL import Image, ImageDraw
    rows = read_jsonl(manifest)
    # Include a range of situations instead of only the first scenario.
    selected, seen = [], set()
    for row in rows:
        if row.get("scenario") not in seen:
            selected.append(row)
            seen.add(row.get("scenario"))
        if len(selected) >= count:
            break
    canvas = Image.new("RGB", (224 * 4, 264 * max(1, (len(selected) + 3) // 4)), "#e9edf1")
    draw = ImageDraw.Draw(canvas)
    for i, row in enumerate(selected):
        x, y = (i % 4) * 224, (i // 4) * 264
        with Image.open(resolve_image(manifest, row)) as frame:
            canvas.paste(frame.convert("RGB"), (x, y))
        states = ["-" if not valid else ("C", "B", "?")[value]
                  for value, valid in zip(row["labels"]["collision"], row["labels"]["collision_valid"])]
        draw.text((x + 4, y + 228), row.get("scenario", row["source"]), fill="#17202c")
        summary = ("C:%d B:%d excluded:%d" % (states.count("C"),states.count("B"),states.count("-"))) if row.get("motions") else "L/S/R: " + " ".join(states)
        draw.text((x + 4, y + 244), row["split"] + "  " + summary, fill="#17202c")
    display(canvas)
    print("C=clear / B=blocked / ?=unknown. 원본 RGB 224×224를 그대로 표시합니다.")


def show_history(directory):
    from IPython.display import HTML, display
    history = read_json(Path(directory) / "history.json")
    losses = [row["train_loss"] for row in history]
    lo, hi = min(losses), max(losses)
    points = " ".join("%g,%g" % (35 + 430 * i / max(1, len(losses) - 1),
                                110 - 80 * (value - lo) / max(hi - lo, 1e-9))
                      for i, value in enumerate(losses))
    title = html.escape(Path(directory).name)
    display(HTML('<svg width="500" height="145" viewBox="0 0 500 145" role="img" aria-label="training loss">'
                 '<rect width="500" height="145" fill="#f5f7fa"/><text x="12" y="22">' + title +
                 ' / train loss</text><polyline fill="none" stroke="#167b74" stroke-width="2" points="' + points +
                 '"/>' + "".join('<circle cx="%g" cy="%g" r="3" fill="#167b74"/>' %
                                 tuple(map(float, point.split(","))) for point in points.split()) +
                 '<text x="12" y="137">epoch 1 → %d | loss %.5f → %.5f</text></svg>' % (len(losses), losses[0], losses[-1])))
    print("마지막 epoch의 검증 회귀 검사:", history[-1]["passes_non_regression"])


class TrainingSession:
    def __init__(self, manifest="latest", mode="demo", head_epochs=10, joint_epochs=5,
                 batch_size=16, device="auto", seed=42, threads=4, contract_path="auto"):
        import torch
        from .model import init_backbone, load_checkpoint

        if mode not in ("demo", "train", "road"):
            raise ValueError("mode must be 'demo', 'train' or 'road'")
        if min(head_epochs, joint_epochs, batch_size, threads) < 1:
            raise ValueError("Epochs, batch_size and threads must be positive")
        self.manifest = resolve_manifest(manifest)
        self.spec = resolve_contract(self.manifest, contract_path)
        self.audit = readiness(self.manifest, self.spec)
        if mode == "train" and not self.audit["training_allowed"]:
            raise ValueError("본 학습 데이터가 부족합니다: " + "; ".join(self.audit["blockers"]))
        if mode == "road" and not self.audit["road_training_allowed"]:
            raise ValueError("도로 학습에는 분리된 train/val/test의 유효 목표점이 필요합니다")
        self.mode = mode
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this Python environment; use cpu or install a matching CUDA torch build")
        torch.set_num_threads(threads)
        # A different contract must have its own backbone; never replace the supplied one.
        self.backbone = ROOT / "artifacts/shared_backbone.pt"
        if digest(self.spec) != digest(contract()):
            self.backbone = ROOT / "artifacts" / ("backbone_" + digest(self.spec)[:16] + ".pt")
        if not self.backbone.exists():
            print("공식 ImageNet 백본을 한 번 내려받습니다.")
            init_backbone(self.backbone, self.spec)
        _, record = load_checkpoint(self.backbone, self.spec)
        if record["initialization"] != "IMAGENET1K_V2" or record["kind"] != "backbone":
            raise ValueError("Use the official shared ImageNet backbone for this notebook")
        self.options = {"mode": mode, "head_epochs": 1 if mode == "demo" else head_epochs,
                        "joint_epochs": 1 if mode == "demo" else joint_epochs, "batch_size": batch_size,
                        "device": self.device, "seed": seed, "max_batches": 1 if mode == "demo" else None}
        self.fingerprints = {str(self.manifest): file_hash(self.manifest),
                             str(self.manifest.with_suffix(".meta.json")): file_hash(self.manifest.with_suffix(".meta.json")),
                             str(self.backbone): file_hash(self.backbone)}
        self.directory = unique_run("notebook_" + mode)
        self.directory.mkdir(parents=True)
        self.signature = digest({"options": self.options, "inputs": self.fingerprints, "contract": self.spec})
        write_json(self.directory / "settings.json", {"options": self.options, "inputs": self.fingerprints,
                   "contract": self.spec, "signature": self.signature, "deployment_ready": False})
        write_json(self.directory / "readiness.json", self.audit)
        print("모드:", mode, "| 장치:", self.device, "| 결과:", self.directory)
        if mode == "demo":
            print("실행 확인용: 단계별 1 epoch / 1 batch. 생성 모델은 실차 구동용이 아닙니다.")

    def _step(self, name, action):
        for path, expected in self.fingerprints.items():
            if file_hash(path) != expected:
                raise ValueError("Input changed during notebook execution: " + path)
        marker = self.directory / (name + ".done.json")
        if marker.exists():
            saved = read_json(marker)
            if saved["signature"] != self.signature or any(file_hash(p) != h for p, h in saved["files"].items()):
                raise ValueError("Completed step changed; start a new notebook session")
            print(name + ": 완료한 결과 재사용")
            return saved["result"]
        result, files = action()
        write_json(marker, {"signature": self.signature, "result": result,
                            "files": {str(Path(p).resolve()): file_hash(p) for p in files}})
        return result

    def _train(self, task, checkpoint):
        from .learning import train

        def action():
            result = train(task, checkpoint, self.manifest, self.spec, self.directory / task,
                           epochs=self.options["joint_epochs" if task == "joint" else "head_epochs"],
                           batch_size=self.options["batch_size"], device=self.device,
                           seed=self.options["seed"], max_batches=self.options["max_batches"])
            result["selected"] = result["candidate"] or result["last"]
            result["selection"] = "validation_non_regression_candidate" if result["candidate"] else "last_epoch_for_evaluation_only"
            files = [result["last"], self.directory / task / "history.json", self.directory / task / "run.json"]
            if result["candidate"]:
                files.append(result["candidate"])
            return result, files
        return self._step(task, action)

    def train_heads(self):
        tasks = ("road",) if self.mode == "road" else ("collision", "road")
        return {task: self._train(task, self.backbone) for task in tasks}

    def merge(self):
        from .artifacts import merge_heads
        if self.mode == "road":
            raise ValueError("도로 단독 학습 결과입니다. 동일 규격·백본의 학습된 충돌 헤드가 있어야 병합할 수 있습니다")
        heads = self.train_heads()
        target = self.directory / "merged.pt"

        def action():
            result = merge_heads(self.backbone, heads["collision"]["selected"], heads["road"]["selected"],
                                 target, self.spec, self.manifest)
            return {"checkpoint": str(target), "parity": result}, [target, target.with_suffix(".merge.json")]
        return self._step("merge", action)

    def fine_tune(self):
        merged = self.merge()
        joint = self._train("joint", merged["checkpoint"])
        selected = joint["candidate"] or (joint["last"] if self.mode == "demo" else merged["checkpoint"])
        result = {"checkpoint": selected, "joint": joint, "deployment_ready": False,
                  "selection": "joint_candidate" if joint["candidate"] else
                               ("demo_last_epoch" if self.mode == "demo" else "merged_fallback_joint_did_not_pass")}
        write_json(self.directory / "selection.json", result)
        return result

    def evaluate(self):
        from .learning import evaluate
        selected = ({"checkpoint": self.train_heads()["road"]["selected"]}
                    if self.mode == "road" else self.fine_tune())

        def action():
            result, files = {}, []
            for split in ("val", "test"):
                target = self.directory / ("metrics_" + split + ".json")
                result[split] = evaluate(selected["checkpoint"], self.manifest, self.spec, split, self.device, target)
                files.append(target)
            return result, files
        return self._step("evaluation", action)

    def export(self):
        from .artifacts import export_onnx, reference_pack, run_onnx, compare_packs
        selected = self.fine_tune()

        def action():
            folder = self.directory / "export"
            onnx, reference, outputs = folder / "jetank.onnx", folder / "reference.npz", folder / "onnx_outputs.npz"
            numeric = export_onnx(selected["checkpoint"], onnx, self.spec)
            reference_pack(selected["checkpoint"], self.manifest, reference, self.spec)
            run_onnx(onnx, reference, outputs)
            parity = compare_packs(reference, outputs, self.spec, self.manifest, logit_atol=1e-4, coordinate_atol=1e-3 if pixel_waypoints(self.spec) else 5e-6)
            result = {"checkpoint": selected["checkpoint"], "onnx": str(onnx), "reference": str(reference),
                      "onnx_parity": numeric, "validation_image_parity": parity, "mode": self.mode,
                      "deployment_ready": False, "next": "Build FP16 TensorRT engine and measure latency on the target Jetank; evaluate real driving separately."}
            write_json(folder / "export_report.json", result)
            return result, list(folder.iterdir())
        return self._step("export", action)
