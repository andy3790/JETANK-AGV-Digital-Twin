"""Read original photos without modifying them; fixed chronological holdouts."""
from collections import Counter
from pathlib import Path
import re
import uuid

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from .contract import MEAN, STD, digest, file_hash

ROOT = Path(__file__).resolve().parents[1]


def build_manifest(root=ROOT):
    rows = []
    groups = [("collision", "dataset/blocked", 0), ("collision", "dataset/free", 1),
              ("road", "dataset_xy_test", None)]
    seen = set()
    for task, folder, label in groups:
        items = []
        for path in (root / folder).glob("*.jpg"):
            capture = uuid.UUID(re.search(r"[0-9a-f]{8}-[0-9a-f-]{27}", path.stem).group())
            if capture.version != 1:
                raise ValueError("Chronological split requires capture UUID1: " + str(path))
            with Image.open(path) as image:
                if image.size != (224, 224) or image.mode != "RGB":
                    raise ValueError("Expected original RGB224 photo: " + str(path))
            sha = file_hash(path)
            if sha in seen:
                raise ValueError("Duplicate original image; group duplicates before splitting")
            seen.add(sha)
            target = label if task == "collision" else [(int(v) - 50) / 50 for v in path.stem.split("_")[1:3]]
            items.append({"path": path.relative_to(root).as_posix(), "sha256": sha,
                          "capture_uuid_time": capture.time, "task": task, "target": target})
        items.sort(key=lambda x: (x["capture_uuid_time"], x["path"]))
        if len(items) < 10:
            raise ValueError("At least ten photos per source group are required")
        ntrain, nval = int(len(items) * .6), int(len(items) * .2)
        for i, item in enumerate(items):
            item["split"] = "train" if i < ntrain else ("val" if i < ntrain + nval else "test")
            rows.append(item)
    return {"version": "original-photos-chronological-v1", "rows": rows,
            "split_method": "Per source group, sort UUID1 capture time: first 60% train, next 20% val, last 20% test",
            "limitations": ["One collection session per task; holdouts are not independent sessions",
                            "Nearby frames may remain visually similar despite disjoint hashes",
                            "All 50 road y labels are 49 percent; vertical generalization is untested"],
            "dataset_hash": digest([{k: r[k] for k in ("path", "sha256", "target", "split")} for r in rows]),
            "counts": dict(Counter(r["task"] + "/" + r["split"] for r in rows))}


class Photos(Dataset):
    def __init__(self, rows, task, augment=False, root=ROOT):
        self.rows, self.task, self.augment, self.root = rows, task, augment, root
        self.jitter = transforms.ColorJitter(*([.1] * 3 if task == "collision" else [.3] * 3), hue=.1 if task == "collision" else .3)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as source:
            image = source.convert("RGB")
        target = torch.tensor(row["target"], dtype=torch.long if self.task == "collision" else torch.float32)
        if self.augment:
            image = self.jitter(image)
            if self.task == "road" and torch.rand(()) < .5:
                image = TF.hflip(image)
                target[0] = -target[0]
        image = TF.to_tensor(image)
        if self.task == "road":
            image = image[[2, 1, 0]]  # Preserve the original road notebook's BGR convention.
        return TF.normalize(image, MEAN, STD), target
