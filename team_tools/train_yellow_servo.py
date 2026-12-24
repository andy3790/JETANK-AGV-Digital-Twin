"""Fit an RGB-only turn preview and categorical outer-stripe location on session-disjoint Blender drives."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent / 'jetson_upload'))
from junction_control import features, Servo


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(5, 20, 3, 2, 1)
        self.c2 = nn.Conv2d(20, 28, 3, 2, 1)
        self.fc = nn.Linear(28 * 7 * 7, 160)
        self.out = nn.Linear(160, 12 + 3 * 29)
    def forward(self, x):
        x = self.c2(self.c1(x).relu()).relu().flatten(1)
        return self.out(self.fc(x).relu())


def dataset(data, split, recovery=False, planner=False):
    X = []
    Y = []
    U = []
    D = []
    sessions = []
    for f in sorted(data.glob('*/session.json')):
        j = json.loads(f.read_text())
        path = f.parent
        if j['split'] != split or not (path / 'outer_rows.npy').exists():
            continue
        with np.load(path / 'frames.npz') as z:
            X.append(features(z['grid']))
            Y.append(np.load(path/"planned_targets.npy") if planner else np.load(path/"merge_targets.npy") if recovery else z["targets"])
            U.append(np.load(path / 'outer_rows.npy'))
            D.append(z['reverse'])
        sessions.append(j['seed'])
    return ([torch.tensor(np.concatenate(v), device='cuda') for v in (X, Y, U, D)], sessions)


def loss(net, x, y, u, d):
    result = net(x)
    aux = result[:, :12].reshape(-1, 2, 6)[torch.arange(len(x), device=x.device), d]
    dx = (aux - y).abs()
    steer = F.smooth_l1_loss(aux[:, 0], y[:, 0], beta=0.16)
    logits = result[:, 12:].reshape(-1, 3, 29)
    bins = torch.arange(28, device=x.device) * 8 + 4
    valid = u >= 0
    soft = F.softmax(-0.5 * ((u[:, :, None] - bins) / 5.5).square(), dim=2) * valid[:, :, None]
    soft = torch.cat((soft, (~valid)[:, :, None]), 2)
    cross = -(soft * F.log_softmax(logits, dim=2)).sum(2)
    l = 2 * steer + 0.14 * dx[:, 1].mean() + 0.18 * dx[:, 2].mean() + 0.3 * dx[:, 3].mean() + 0.18 * dx[:, 4:].mean() + 0.5 * cross.mean()
    return (l, dx[:, 0], logits)


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    train, ts = dataset(a.data, 'train', a.recovery, a.planner)
    val, vs = dataset(a.data, 'val', a.recovery, a.planner)
    X, Y, U, D = train
    assert not set(ts) & set(vs)
    net = Net().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=0.00012)
    best = None
    history = []
    for epoch in range(a.epochs):
        net.train()
        for ids in torch.randperm(len(X), device='cuda').split(144):
            x = X[ids].clone()
            n = len(x)
            rand = lambda *s: torch.rand(*s, device='cuda')
            # Exposure, saturation, room variation and local veiling change appearance but preserve the road labels.
            x[:, :1] = x[:, :1] * (0.73 + 0.52 * rand(n, 1, 1, 1)) + 0.105 * (rand(n, 1, 1, 1) - 0.5)
            x[:, 1:] = x[:, 1:] * (0.58 + 0.85 * rand(n, 1, 1, 1)) + 0.12 * (rand(n, 4, 1, 1) - 0.5)
            x += torch.randn_like(x) * 0.022
            if epoch % 3 != 0:
                x[:n // 4, :, :5] = x[:n // 4, :, :5] * 0.16
            l, _, _ = loss(net, x, Y[ids], U[ids], D[ids])
            opt.zero_grad(set_to_none=True)
            l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            errors = []
            counts = []
            miss = []
            false = []
            for batch in zip(*(t.split(256) for t in val)):
                _, e, z = loss(net, *batch)
                u = batch[2]
                b = z.argmax(2)
                valid = u >= 0
                errors.extend(e.cpu().numpy())
                counts.extend(abs(b * 8 + 4 - u)[valid & (b < 28)].cpu().numpy())
                miss.extend((b[valid] == 28).float().cpu().numpy())
                false.extend((b[~valid] != 28).float().cpu().numpy())
            metric=dict(epoch=epoch+1,mean_turn_error=float(np.mean(errors)),predicted_xy_mae=float(np.mean(counts)),miss=float(np.mean(miss)),false_visible=float(np.mean(false)))
            score = metric['mean_turn_error'] + 0.003 * metric['predicted_xy_mae'] + 0.12 * (metric['false_visible'] + metric['miss'])
            if best is None or score < best[0]:
                best = (score, metric, {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()})
            history.append(metric)
        if (epoch + 1) % 10 == 0:
            print(metric, flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    weights = {}
    for name in ('c1', 'c2', 'fc', 'out'):
        wt = best[2][name + '.weight']
        weights[name + '_w'] = wt.reshape(wt.shape[0], -1)
        weights[name + '_b'] = best[2][name + '.bias']
    np.savez_compressed(a.output / 'junction_servo.npz', **weights)
    summary=dict(best=best[1],train_sessions=ts,val_sessions=vs,train=len(X),val=len(val[0]),device=torch.cuda.get_device_name(),recovery=a.recovery,planner=a.planner,seed=a.seed,history=history)
    (a.output / 'fit.json').write_text(json.dumps(summary, indent=1))
    # Compare the actual Nano NumPy convolutions to PyTorch on nonuniform RGB.
    net.load_state_dict({k: torch.tensor(v) for k, v in best[2].items()})
    runtime = Servo(a.output / 'junction_servo.npz')
    rgb = np.random.default_rng(19326).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    x = features(rgb.reshape(28, 8, 28, 8, 3).mean((1, 3), dtype=np.float32))
    expected = net(torch.from_numpy(x).cuda()[None]).detach().cpu().numpy()[0]
    for i, direction in enumerate(('forward', 'reverse')):
        tr, pr = runtime.predict(rgb, direction)
        np.testing.assert_allclose(tr, np.clip(expected[6 * i], -1, 1), atol=3e-05)
        ref = F.softmax(torch.from_numpy(expected[12:].reshape(3, 29)), dim=1).numpy()
        np.testing.assert_allclose(pr, ref, atol=2e-05)
    print('selected', best[1], flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--planner', action='store_true')
    p.add_argument('--recovery', action='store_true')
    p.add_argument('--epochs', type=int, default=66)
    p.add_argument('--seed', type=int, default=371921)
    main(p.parse_args())
