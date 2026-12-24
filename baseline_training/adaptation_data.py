"""Validation and loaders for paired synthetic labels and original-photo replay."""
from collections import defaultdict
import json
from pathlib import Path
import math

from .contract import file_hash
from .data import Photos, ROOT


def load_synthetic(path, verify=True):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("status") != "complete":
        raise ValueError("Synthetic collection is incomplete")
    groups, hashes, seeds = {}, {}, {}
    variants = defaultdict(list)
    counts = defaultdict(int)
    for row in data["rows"]:
        split = row["split"]
        if split not in ("train", "val", "test"):
            raise ValueError("Unknown data split")
        for key, table in ((row["group"], groups), (row["sha256"], hashes),
                           ((row["layout_seed"], row["frame_seed"]), seeds)):
            if key in table and table[key] != split:
                raise ValueError("Scene group or identical image leaked across splits")
            table[key] = split
        if verify and file_hash(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Synthetic photo fingerprint mismatch")
        if row["collision_target"] not in (0, 1):
            raise ValueError("Invalid binary label")
        if row["variant"] not in ("clear", "blocked", "side_object") or row["collision_target"] != int(row["variant"] != "blocked"):
            raise ValueError("Paired scene / footprint label disagreement")
        variants[row["group"]].append(row["variant"])
        if row["variant"] == "blocked" and not row["obstacle_visible"]:
            raise ValueError("Occluded positive example")
        if row["variant"] == "side_object" and not row.get("side_object_visible"):
            raise ValueError("Off-camera side object is not a hard negative")
        if row["road_target"] is not None and not row["road_visible"]:
            raise ValueError("Invisible road label")
        if row["road_target"] is not None:
            xy = row["road_target"]
            if len(xy) != 2 or not all(math.isfinite(v) and abs(v) <= 1 for v in xy) or abs(xy[1] + .02) > 1e-6:
                raise ValueError("Road label must use the original image-space row")
        counts[split] += 1
    if not all(counts[s] for s in ("train", "val", "test")):
        raise ValueError("Need train, validation and test scene groups")
    if any(sorted(v) != ["blocked", "clear", "side_object"] for v in variants.values()):
        raise ValueError("Each scene group needs its three paired variants")
    return data


def task_rows(data, task, split):
    field = "collision_target" if task == "collision" else "road_target"
    return [dict(row, task=task, target=row[field], domain="synthetic") for row in data["rows"]
            if row["split"] == split and row[field] is not None]


def replay_weights(rows, task, real_fraction=.5):
    """Equal domain mass; collision classes also balanced within each domain."""
    if not math.isfinite(real_fraction) or not 0 < real_fraction < 1:
        raise ValueError("Real replay fraction must be between zero and one")
    keys = [(r["domain"], r["target"] if task == "collision" else None) for r in rows]
    counts = defaultdict(int)
    for key in keys:
        counts[key] += 1
    domains = {d for d, _ in counts}
    if domains != {"real", "synthetic"}:
        raise ValueError("Replay requires both real and synthetic training examples")
    groups_per_domain = {d: sum(k[0] == d for k in counts) for d in domains}
    mass = {"real": real_fraction, "synthetic": 1 - real_fraction}
    return [mass[key[0]] / groups_per_domain[key[0]] / counts[key] for key in keys]
