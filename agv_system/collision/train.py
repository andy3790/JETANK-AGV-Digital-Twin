"""Opt-in, short collision-only fine tuning. Never used by the parity command."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from mobilenetv2_tools.jetank_ml.common import file_hash, write_json
from mobilenetv2_tools.jetank_ml.model import state_hash
from .model import PASSAGE, load_experiment, require
from .samples import LAB, datasets, read_bgr


def train(root, out, steps):
    require(1 <= steps <= 32, "Use 1..32 mini-batches for this experiment")
    torch.set_num_threads(2)
    exp = load_experiment(root)
    groups, sources = datasets(exp)
    rows = groups["train"]
    batch_size, seed, lr = 8, 194, .00015
    order = np.random.default_rng(seed).permutation(len(rows))
    require(steps * batch_size <= len(order), "Insufficient train rows")
    out.mkdir(parents=True, exist_ok=False)
    model = exp.combined
    # Keep ImageRoad, BN buffers and V6 tail in eval throughout.
    frozen = [state_hash(module.state_dict()) for module in (model.road, model.tail)]
    model.head.requires_grad_(True).train()
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=lr, weight_decay=.01)
    losses = []
    with ZipFile(exp.root / PASSAGE / LAB, "r") as archive:
        for indices in order[:steps * batch_size].reshape(steps, batch_size):
            batch = [rows[i] for i in indices]
            inputs = [exp.inputs(read_bgr(archive.read(s.name)), speed_mps=s.ego[0], yaw_rate_rps=s.ego[1])
                      for s in batch]
            image, motion = [torch.cat(items) for items in zip(*inputs)]
            labels = torch.from_numpy(np.stack([s.target for s in batch])).long()
            optimizer.zero_grad(set_to_none=True)
            logits = model(image, motion)[2]
            loss = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-1)
            require(torch.isfinite(loss), "Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
    require(frozen == [state_hash(module.state_dict()) for module in (model.road, model.tail)],
            "Frozen weights or buffers changed")
    state = model.head.state_dict()
    result = dict(experimental=True, deployment_ready=False, source=exp.evidence, split="train",
                  dataset=sources["gap_merge"], seed=seed, batch_size=batch_size, steps=steps, lr=lr,
                  loss=losses, frozen_unchanged=True, head_hash=state_hash(state))
    require(result["head_hash"] != exp.delivery["head_hash"], "No head update")
    path = out / "experimental_head.pt"
    torch.save(dict(head_state=state, **result), path)
    result["sha256"] = file_hash(path)
    write_json(out / "train.json", result)
    print(result["loss"], result["head_hash"], result["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New experiment directory under artifacts")
    parser.add_argument("--steps", type=int, required=True)
    options = parser.parse_args()
    train(options.root, options.out, options.steps)
