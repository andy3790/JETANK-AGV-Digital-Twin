"""Read versioned synthetic labels in place. Never extract training code or checkpoints."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from posixpath import normpath
from zipfile import ZipFile

import numpy as np
from PIL import Image

from mobilenetv2_tools.jetank_ml.common import digest, file_hash
from mobilenetv2_tools.jetank_ml.motion import candidates
from .model import PASSAGE, require

LAB = "JETANK_Collision_Lab_Passage_V6.zip"
MERGE = "JETANK_Collision_Lab_Passage_V6/support/runs/gap_merge/"
TEST = "comparison_data.zip"


@dataclass
class Sample:
    name: str
    session: str
    image_hash: str
    ego: tuple
    target: np.ndarray  # -1 is masked, not an unknown class example


def read_bgr(raw):
    with Image.open(BytesIO(raw)) as image:
        require(image.size == (224, 224), "Unexpected frame size")
        return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()


def check_disjoint(groups):
    for attr in ("session", "image_hash"):
        seen = set()
        for name, samples in groups.items():
            values = {getattr(row, attr) for row in samples}
            require(not seen.intersection(values), f"{name} overlaps another split by {attr}")
            seen.update(values)


def read_manifest(path, prefix, spec, expected):
    groups = defaultdict(list)
    states = {candidates(spec, ego).tobytes(): tuple(ego) for ego in spec["motion"]["label_states"]}
    manifest = sha256()
    dataset = sha256(b"[")
    split_keys = []
    with ZipFile(path, "r") as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())), "Duplicate ZIP entry")
        meta = json.loads(archive.read(prefix + "dataset.meta.json"))
        require(digest(meta["contract"]) == meta["contract_hash"] == digest(spec), "Data contract mismatch")
        if expected:
            for key in ("dataset_version", "split_version"):
                require(meta[key] == expected[key], f"Delivery {key} mismatch")
        images = {}
        with archive.open(prefix + "dataset.jsonl") as stream:
            for line in stream:
                manifest.update(line)
                if not line.strip():
                    continue
                row = json.loads(line)
                # Stream the same canonical JSON list as jetank_ml.data.save_manifest.
                if split_keys:
                    dataset.update(b",")
                dataset.update(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
                split = row["split"]
                split_keys.append((row["id"], split, row["session_id"]))
                require(row["source"] == "synthetic" and row["ego_state_source"] == "synthetic_counterfactual"
                        and row["preprocess_version"] == spec["preprocess_version"], "Unexpected sample source")
                motion = np.asarray(row["motions"], np.float32)
                require(motion.shape == (16, 5) and motion.tobytes() in states, "Noncanonical motion row")
                ego = states[motion.tobytes()]
                labels = row["labels"]
                truth, valid = labels["collision"], labels["collision_valid"]
                require(len(truth) == len(valid) == 16 and all(type(v) is bool for v in valid),
                        "Invalid collision mask")
                target = np.array([t if v else -1 for t, v in zip(truth, valid)])
                require(target.dtype.kind in "iu" and np.all((target[np.array(valid)] >= 0) &
                        (target[np.array(valid)] < 3)), "Invalid collision class")
                name = normpath(prefix + row["image"])
                fingerprint = row["image_sha256"]
                if name not in images:
                    images[name] = sha256(archive.read(name)).hexdigest()
                require(images[name] == fingerprint, "Image hash mismatch")
                groups[split].append(Sample(name, row["session_id"], fingerprint, ego, target))
    dataset.update(b"]")
    require(manifest.hexdigest() == meta["manifest_sha256"] and dataset.hexdigest() == meta["dataset_version"]
            and digest(sorted(split_keys)) == meta["split_version"], "Manifest or split hash mismatch")
    for rows in groups.values():
        unique = {(s.image_hash, s.ego) for s in rows}
        require(len(unique) == len(rows) == len({s.image_hash for s in rows}) * len(states),
                "Duplicate or missing ego condition")
    summary = {k: meta[k] for k in ("manifest_sha256", "dataset_version", "split_version")}
    summary.update(archive=str(path), sha256=file_hash(path), manifest=prefix + "dataset.jsonl",
                   splits={k: dict(images=len({s.image_hash for s in v}), sessions=len({s.session for s in v}),
                                   conditions=len(v)) for k, v in groups.items()})
    return dict(groups), summary


def datasets(experiment):
    folder = experiment.root / PASSAGE
    groups, lab = read_manifest(folder / LAB, MERGE, experiment.spec, experiment.delivery)
    independent, corridor = read_manifest(folder / TEST, "test/", experiment.spec, None)
    require(set(groups) == {"train", "val", "test"} and set(independent) == {"test"}, "Unexpected splits")
    groups["corridor"] = independent["test"]
    check_disjoint(groups)
    return groups, dict(gap_merge=lab, comparison=corridor, session_overlap=0, image_hash_overlap=0)
