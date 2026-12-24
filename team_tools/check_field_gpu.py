"""Exercise the held-encoder CUDA training/export path on temporary geometric fixtures."""
import argparse
from pathlib import Path
import tempfile
import cv2
import numpy as np
from PIL import Image
import torch

from field_recordings import save, sha
from train_field_mask import TrackMask, MEAN, STD, mask_loss, export


def run(checkpoint):
    torch.manual_seed(20261124)
    device = torch.device("cuda")
    model = TrackMask(torch.load(checkpoint, map_location="cpu", weights_only=False)).to(device)
    model.features.eval()
    frozen = {k: v.detach().cpu().clone() for k, v in model.features.state_dict().items()}
    im = np.full((4, 224, 224, 3), 192, np.uint8)
    mask = np.zeros((4, 224, 224), np.uint8)
    for j in range(3):
        points = np.int32([[66 + 22 * j, 223], [85 + 24 * j, 160], [43 + 14 * j, 60]])
        cv2.polylines(im[j], [points], False, (23, 31, 29), 9)
        cv2.polylines(mask[j], [points], False, 1 if j != 2 else 2, 9)
    x = torch.from_numpy(((im.astype(np.float32) / 255. - MEAN) / STD).transpose(0, 3, 1, 2).copy()).to(device)
    y = torch.from_numpy(mask.astype(np.int64)).to(device)
    opt = torch.optim.AdamW(model.decode.parameters(), lr=.001)
    losses = []
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = mask_loss(model(x), y)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
    assert all(torch.equal(v.cpu(), frozen[k]) for k, v in model.features.state_dict().items())
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        rows = []
        for j, im0 in enumerate(im):
            name = "%d.png" % j
            Image.fromarray(im0).save(tmp / name)
            rows.append({"image": name})
        difference = export(model, tmp, rows, tmp)
    return dict(purpose="software_smoke_only", device=torch.cuda.get_device_name(), fixed_encoder=True, backbone_source=sha(checkpoint),
                optimizer_steps=3, fixture_images=4, losses=losses, onnx_max_abs=difference, field_candidate_produced=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    r = run(a.base)
    save(a.out, r)
    print(r)
