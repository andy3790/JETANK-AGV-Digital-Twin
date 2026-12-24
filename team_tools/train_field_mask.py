"""Train only the direction-free road decoder on GPU, with an unchanged MobileNetV2 encoder."""
import argparse
from pathlib import Path
import shutil
import tempfile
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import mobilenet_v2
from PIL import Image
import onnxruntime as ort
from field_recordings import ROOT, load, save, sha
sys.path.insert(0, str(ROOT / "virtual_track"))
from field_twin import approved
sys.path.insert(0, str(ROOT / "team_tools/jetson_upload"))
from auto_track import trace_stripe

MEAN = np.float32([.485, .456, .406])
STD = np.float32([.229, .224, .225])


class TrackMask(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        backbone = mobilenet_v2(weights=None).features
        state = checkpoint["model_state"]
        backbone.load_state_dict({k[len("backbone."):]: v for k, v in state.items() if k.startswith("backbone.")}, strict=True)
        self.features = backbone[:14].requires_grad_(False)
        self.decode = nn.Sequential(nn.Conv2d(24 + 32 + 96 + 3, 32, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 3, 1))

    def forward(self, image):
        x = image
        values = [F.avg_pool2d(image, 4)]
        for i, block in enumerate(self.features):
            x = block(x)
            if i in (3, 6, 13):
                values.append(x if i == 3 else F.interpolate(x, scale_factor=2 if i == 6 else 4, mode="nearest"))
        return self.decode(torch.cat(values, dim=1))


class Samples(Dataset):
    def __init__(self, root, rows):
        self.rows = rows
        self.root = root

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        rgb = np.array(Image.open(self.root / r["image"]).convert("RGB"))
        mask = np.array(Image.open(self.root / r["mask"]))
        return torch.from_numpy(((rgb.astype(np.float32) / 255. - MEAN) / STD).transpose(2, 0, 1).copy()), torch.from_numpy(mask.astype(np.int64))


def mask_loss(logits, labels):
    # Score at full resolution; sparse manually reviewed rows survive downsampling.
    out = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
    return F.cross_entropy(out, labels, weight=out.new_tensor([.35, 2., 2.]), ignore_index=255)


def evaluate(network, root, rows, device):
    network.eval()
    counts = np.zeros((3, 3), np.int64)
    losses = []
    with torch.no_grad():
        for x, y in DataLoader(Samples(root, rows), batch_size=12):
            pred = network(x.to(device))
            losses.append(mask_loss(pred, y.to(device)).item())
            p = F.interpolate(pred, size=(224, 224), mode="bilinear", align_corners=False).argmax(1).cpu().numpy()
            t = y.numpy()
            use = t != 255
            counts += np.bincount((t[use] * 3 + p[use]), minlength=9).reshape(3, 3)
    return dict(loss=float(np.mean(losses)), confusion=counts.tolist(), images=len(rows))


def field_thresholds(model, root, rows, device, thresholds):
    scores = {v: {"positive": 0, "negative": 0, "miss": 0, "false_go": 0, "row_errors": []} for v in thresholds}
    samples = Samples(root, rows)
    model.eval()
    with torch.no_grad():
        for i, r in enumerate(rows):
            image, target = samples[i]
            target = target.numpy()
            probs = model(image[None].to(device)).softmax(1)[0].cpu().numpy()
            rgb = np.array(Image.open(root / r["image"]).convert("RGB"))
            visible = bool(np.any((target == 1) | (target == 2)))
            if not visible and not (target == 0).all():
                continue
            for threshold, score in scores.items():
                path = trace_stripe(rgb[:, :, ::-1], probs, threshold=threshold)
                score["positive" if visible else "negative"] += 1
                score["miss"] += int(visible and not path)
                score["false_go"] += int(not visible and bool(path))
                for x, y in path:
                    xs = np.flatnonzero(target[y] == 1)
                    if len(xs) and xs[0] > 0 and xs[-1] < 223:
                        chunks = np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)
                        score["row_errors"].append(float(min(abs(x - (c[0] + c[-1]) / 2) for c in chunks)))
    for score in scores.values():
        errors = score.pop("row_errors")
        score.update(scored_rows=len(errors), mean_px=float(np.mean(errors)) if errors else None)
    return scores


def export(network, root, samples, out):
    network = network.cpu().eval()
    imgs = np.stack([np.array(Image.open(root / r["image"]).convert("RGB")) for r in samples[:4]])
    x = torch.from_numpy(((imgs.astype(np.float32) / 255. - MEAN) / STD).transpose(0, 3, 1, 2).copy())
    path = out / "auto_track.onnx"
    torch.onnx.export(network, x[:1], str(path), dynamo=False, opset_version=11, input_names=["image"], output_names=["route_logits"])
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        expected = network(x).numpy()
    max_error = 0.
    for i, inp in enumerate(x):
        actual = session.run(None, {"image": inp[None].numpy()})[0][0]
        np.testing.assert_allclose(actual, expected[i], rtol=.0003, atol=.0003)
        max_error = max(max_error, float(np.max(np.abs(actual - expected[i]))))
    np.savez_compressed(out / "mask_reference.npz", bgr=imgs[:, :, :, ::-1], logits=expected)
    return max_error


def _train(backbone, profile_path, manifest, out, epochs):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run")
    if not approved(load(profile_path)):
        raise ValueError("Held-out physical calibration required")
    data = load(manifest)
    if sha(profile_path) != data["profile_sha256"]:
        raise ValueError("Training cameras differ from calibrated profile")
    out.mkdir(exist_ok=False, parents=True)
    groups = {k: [r for r in data["rows"] if r["split"] == k] for k in ("train", "val", "test")}
    sessions = [{r["session"] for r in group} for group in groups.values()]
    if any(a & b for i, a in enumerate(sessions) for b in sessions[i + 1:]):
        raise ValueError("Session split overlap")
    if not all(groups.values()) or not all(any(r["source"] == "real" for r in groups[k]) for k in ("train", "val")):
        raise ValueError("Independent physical train and validation sessions required")
    torch.manual_seed(241124)
    device = torch.device("cuda")
    model = TrackMask(torch.load(backbone, map_location="cpu", weights_only=False)).to(device)
    optimizer = torch.optim.AdamW(model.decode.parameters(), lr=.001)
    root = manifest.parent
    tr = groups["train"]
    num_real = sum(r["source"] == "real" for r in tr)
    num_sim = len(tr) - num_real
    if not num_sim:
        raise ValueError("Measured simulator samples required")
    sampler = WeightedRandomSampler([.35 / num_real if r["source"] == "real" else .65 / num_sim for r in tr], len(tr), replacement=True)
    loader = DataLoader(Samples(root, tr), batch_size=24, sampler=sampler)
    best = float("inf")
    history = []
    for epoch in range(epochs):
        model.train()
        model.features.eval()
        for image, label in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = mask_loss(model(image.to(device)), label.to(device))
            loss.backward()
            optimizer.step()
        val = {}
        for origin in ("real", "sim"):
            val[origin] = evaluate(model, root, [r for r in groups["val"] if r["source"] == origin], device)
        score = .7 * val["real"]["loss"] + .3 * val["sim"]["loss"]
        history.append(dict(epoch=epoch + 1, validation=val))
        if score < best:
            best = score
            torch.save(dict(model_state=model.state_dict(), backbone_sha256=sha(backbone), epoch=epoch + 1), out / "road_following_auto.pt")
    model.load_state_dict(torch.load(out / "road_following_auto.pt", map_location="cpu", weights_only=True)["model_state"])
    calibrated = field_thresholds(model, root, [r for r in groups["val"] if r["source"] == "real"], device, (.32, .40, .48, .56, .64))
    if not all(row["positive"] and row["negative"] for row in calibrated.values()):
        raise ValueError("Review both visible ink and at least one entire no-track frame in the real validation run")

    def rank(threshold):
        row = calibrated[threshold]
        return (row["false_go"], row["miss"], row["mean_px"] if row["mean_px"] is not None else 224., abs(threshold - .48))
    threshold = min(calibrated, key=rank)
    tests = {s: evaluate(model, root, [r for r in groups["test"] if r["source"] == s], device)
           for s in ("real", "sim") if any(r["source"] == s for r in groups["test"])}
    parity = export(model, root, groups["val"], out)
    shutil.copyfile(profile_path, out / "field_profile.json")
    files = ("auto_track.onnx", "mask_reference.npz", "field_profile.json")
    save(out / "auto_candidate.json", dict(status="candidate_for_field_test", sha256={n: sha(out / n) for n in files},
         gpu=torch.cuda.get_device_name(), onnx_max_abs=parity, track_probability=threshold,
         sessions={k: sorted({r["session"] for r in v}) for k, v in groups.items()}))
    save(out / "training_results.json", dict(history=history, test=tests, real_validation_thresholds=calibrated))


def train(backbone, profile_path, manifest, out, epochs=25):
    if out.exists():
        raise FileExistsError(out)
    if epochs < 1:
        raise ValueError("At least one epoch is required")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "candidate"
        _train(backbone, profile_path, manifest, stage, epochs)
        stage.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("backbone", "profile", "dataset", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--epochs", type=int, default=25)
    a = p.parse_args()
    train(a.backbone, a.profile, a.dataset, a.out, a.epochs)
