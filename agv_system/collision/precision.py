"""Optional CUDA precision audit of the same epoch-26 validation split."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from mobilenetv2_tools.jetank_ml.common import write_json
from mobilenetv2_tools.jetank_ml.motion import candidates
from .evaluate import score
from .model import PASSAGE, decisions, load_experiment, require
from .samples import LAB, datasets, read_bgr


def cached_logits(exp, single, archive, rows):
    """Compare the common training optimization of encoding each image only once."""
    images, indices, motions, positions = [], [], [], {}
    for s in rows:
        if s.name not in positions:
            positions[s.name] = len(images)
            images.append(exp.inputs(read_bgr(archive.read(s.name)), speed_mps=s.ego[0],
                                     yaw_rate_rps=s.ego[1])[0])
        indices.append(positions[s.name])
        motions.append(torch.from_numpy(candidates(exp.spec, s.ego)))
    x = torch.cat(images).cuda()
    m = torch.stack(motions).cuda()
    features = torch.cat([single.backbone(batch) for batch in x.split(48)])
    return torch.cat([single.head(f, u) for f, u in zip(features[indices].split(48), m.split(48))]).cpu().numpy()


@torch.inference_mode()
def audit(root, out):
    torch.set_num_threads(2)
    exp = load_experiment(root)
    groups, sources = datasets(exp)
    rows = groups["val"]
    target = np.stack([s.target for s in rows])
    single, joint = exp.collision.cuda(), exp.combined.cuda()
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cudnn=torch.backends.cudnn.version(), batch=48, split="val",
                  inputs=exp.evidence, source=sources["gap_merge"], deployment_ready=False)
    original = torch.backends.cudnn.allow_tf32
    original_matmul = torch.backends.cuda.matmul.allow_tf32
    predictions = {}
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with ZipFile(exp.root / PASSAGE / LAB, "r") as archive:
            for enabled in (False, True):
                torch.backends.cudnn.allow_tf32 = enabled
                parts = []
                for offset in range(0, len(rows), 48):
                    batch = rows[offset:offset + 48]
                    inputs = [exp.inputs(read_bgr(archive.read(s.name)), speed_mps=s.ego[0], yaw_rate_rps=s.ego[1])
                              for s in batch]
                    x, m = [torch.cat(items).cuda() for items in zip(*inputs)]
                    logits = joint(x, m)[2]
                    require(torch.equal(single(x, m), logits), "CUDA standalone and combined logits differ")
                    parts.append(logits.cpu().numpy())
                logits = np.concatenate(parts)
                predictions[enabled] = decisions(logits, exp.spec)
                report[f"cudnn_tf32_{enabled}"] = score(target, logits, exp.spec)
                cached = cached_logits(exp, single, archive, rows)
                report[f"cached_single_tf32_{enabled}"] = score(target, cached, exp.spec)
    finally:
        torch.backends.cudnn.allow_tf32 = original
        torch.backends.cuda.matmul.allow_tf32 = original_matmul
    changed = (predictions[False] != predictions[True]) & (target >= 0)
    report["changed_states"] = [int(changed.sum()), int((target >= 0).sum())]
    report["alone_joint_logits_equal"] = True
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "precision.json", report)
    print(report["cudnn_tf32_False"], report["cudnn_tf32_True"], report["changed_states"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    audit(options.root, options.out)
