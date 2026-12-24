"""Test branch coordinates and PyTorch/Nano parity on five independent simulated camera sessions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from train_yellow_servo import Net
from junction_control import Servo, features


def evaluate(a):
    model = Net().cuda().eval()
    with np.load(a.weights) as archive:
        weights = {k: torch.from_numpy(archive[k]).cuda() for k in archive.files}
    state = model.state_dict()
    for layer in ("c1", "c2", "fc", "out"):
        for suffix, parameter in (("_w", ".weight"), ("_b", ".bias")):
            key = layer + parameter
            state[key] = weights[layer + suffix].reshape(state[key].shape)
    model.load_state_dict(state)
    servo = Servo(a.weights)
    errors, seeds = [], []
    missed = visible = hidden = false_visible = count = parity_count = 0
    worst_turn = worst_probability = 0.
    with torch.no_grad():
        for path in sorted(a.data.glob("*/session.json")):
            session = json.loads(path.read_text())
            if session["split"] != "test":
                continue
            seeds.append(session["seed"])
            rows = np.load(path.with_name("outer_rows.npy"))
            with np.load(path.with_name("frames.npz")) as recordings:
                grids = recordings["grid"]
            for offset in range(0, len(rows), 144):
                grid = grids[offset:offset+144]
                expected = torch.from_numpy(rows[offset:offset+144]).cuda()
                image = torch.from_numpy(features(grid)).cuda()
                embedding = model.fc(model.c2(model.c1(image).relu()).relu().flatten(1)).relu()
                output = model.out(embedding)
                probability = output[:,12:].reshape(-1,3,29).softmax(2)
                best = probability.argmax(2)
                valid = expected >= 0
                seen = best < 28
                visible += int(valid.sum())
                hidden += int((~valid).sum())
                missed += int((valid & ~seen).sum())
                false_visible += int((~valid & seen).sum())
                errors.extend((8*best+4-expected).abs()[valid & seen].cpu().tolist())
                count += len(grid)
                if offset == 0:
                    for direction, index in (("forward",0), ("reverse",1)):
                        i = 7*index
                        turn = output[i,6*index].clamp(-1,1)
                        if "corner_first" in weights:
                            activation = (weights["corner_first"] @ embedding[i] + weights["corner_bias"]).relu()
                            delta, logit = (weights["corner_out"] @ activation + weights["corner_out_bias"])[2*index:2*index+2]
                            gate = ((logit.sigmoid()-.5)/.36).clamp(0,1)
                            turn = (turn+delta.clamp(-.55,.55)*gate).clamp(-1,1)
                        actual_turn, actual_prob = servo.predict_grid(grid[i].astype(np.float32),direction)
                        worst_turn = max(worst_turn, abs(actual_turn-float(turn)))
                        worst_probability = max(worst_probability, float(np.max(abs(actual_prob-probability[i].cpu().numpy()))))
                        parity_count += 1
    assert len(set(seeds)) == 5 and count == 2160
    assert worst_turn < .0002 and worst_probability < .0002
    report = dict(frames=count, sessions=seeds, device=torch.cuda.get_device_name(),
                  target_rows_visible=visible, target_rows_hidden=hidden, missed=missed, false_visible=false_visible,
                  predicted_visible_and_labeled=len(errors), conditional_x_mean_px=float(np.mean(errors)),
                  conditional_x_p95_px=float(np.percentile(errors,95)), parity_samples=parity_count,
                  numpy_torch_turn_max=worst_turn, numpy_torch_probability_max=worst_probability)
    a.out.write_text(json.dumps(report,indent=1),encoding="utf8")
    print(report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("data","weights","out"):
        parser.add_argument(key,type=Path)
    evaluate(parser.parse_args())
