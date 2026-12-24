"""Exercise the actual upload entry point on independent old edge tests, blank/lost roads, and invalid sensors."""
import argparse
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from PIL import Image


def fork_regression():
    from junction_stripe import StripeObserver
    observer = StripeObserver()
    rows = np.array([[13.,200.5],[13.,140.5],[13.,80.5]],np.float32)
    probability = np.full((3,29),.001,np.float32)
    probability[:,1] = .92
    probability[:,9] = .053
    def frame(yellow,orange):
        rgb = np.full((224,224,3),220,np.uint8)
        if yellow:
            rgb[yellow:yellow+40,0:170] = (216,197,48)
        if orange:
            rgb[35:63,112:161] = (209,118,57)
        rgb[:,7:20] = 48
        rgb[:,66:88] = 50
        return rgb
    def near(sensor,t):
        grid = sensor.reshape(28,8,28,8,3).mean((1,3),dtype=np.float32)
        corrected,visible,_,_ = observer.observe(sensor,grid,probability,rows,np.full(3,.98),.99,t,"forward")
        assert visible[0] >= .6
        return float(corrected[0,0])
    first = near(frame(None,False),10.)
    entered_view = near(frame(101,True),10.05)
    observer.reset()
    beyond = near(frame(179,True),20.)
    assert 7 <= first <= 20 and 7 <= entered_view <= 20 and 66 <= beyond <= 88
    return dict(before_marker=first, continuous_strand=entered_view, cold_downstream_strand=beyond)


def verify(a):
    sys.path.insert(0, str(a.upload))
    from jetank_setup import make_controller, drive_step, reference
    from road_lab import MEAN, STD, sigmoid
    from road_control import ROWS
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    network = ort.InferenceSession(str(a.kit / 'models/road_field_fp32.onnx'), opts, providers=['CPUExecutionProvider'])
    spec = reference(a.upload)
    def create(direction):
        return make_controller('junction', a.upload, a.upload / 'no_calibration_test', spec, direction)
    def predict(rgb):
        x = np.ascontiguousarray(((rgb / np.float32(255.0) - MEAN) / STD).transpose(2, 0, 1)[None])
        p, v, r = network.run(None, {'image': x})
        return (p[0], sigmoid(v[0]), float(sigmoid(r).ravel()[0]))
    def step(ctl, rgb, raw, n, speed=0.39, age=0.04):
        t = 10.0 + n / 21
        return drive_step(ctl, rgb[:, :, ::-1], *raw, speed, t, t - age)[0]
    rows = [json.loads(s) for s in (a.kit / 'data/manifest.jsonl').read_text().splitlines()]
    counts = {}
    errors = {'raw': [], 'applied': []}
    threshold = 0.6
    with ZipFile(a.kit / 'data/edge_and_corner_2272.zip') as z:
        for q in rows:
            if q['split'] != a.split:
                continue
            rgb = np.array(Image.open(io.BytesIO(z.read(q['image']))).convert('RGB'))
            raw = p, v, r = predict(rgb)
            ctl = create('reverse' if q['reverse'] else 'forward')
            # Cold observation; static images test the recovered gate, not a driven trajectory.
            for n in (0, 1, 2, 3, 4, 5, 6, 7, 8):
                cmd = step(ctl, rgb, raw, n)
            obs = ctl.junction_stats
            gate = bool(cmd is not None)
            labels = q['labels']
            valid = bool(labels['waypoint_visible_valid'][0] and labels['road_visible_valid'])
            if not valid:
                continue
            visible = bool(labels['road_visible'] and labels['waypoint_visible'][0])
            group = 'visible' if visible else 'hidden'
            stat = counts.setdefault(group, {'count': 0, 'raw_go': 0, 'applied_go': 0})
            stat['count'] += 1
            stat['raw_go'] += int(r >= threshold and v[0] >= threshold)
            stat['applied_go'] += int(gate)
            if visible and labels['waypoint_valid'][0]:
                x = labels['waypoints_px'][0][0]
                if v[0] >= threshold and r >= threshold:
                    errors['raw'].append(abs(p[0, 0] - x))
                if gate:
                    errors['applied'].append(abs(obs['used_points'][0][0] - x))
    cases = []
    zero = 0
    restore = 0
    with ZipFile(a.evidence) as archive:
        for variant in range(3):
            for direction in ('fwd', 'rev'):
                name = 'normal_%d_%s' % (variant, direction)
                with np.load(io.BytesIO(archive.read('start_evidence/' + name + '.npz'))) as z:
                    normal = z['normal']
                    erased = z['erased']
                r0 = predict(normal)
                r1 = predict(erased)
                ctl = create('reverse' if direction == 'rev' else 'forward')
                before = [step(ctl, normal, r0, n) is not None for n in range(10)]
                while_erased = [step(ctl, erased, r1, n) is not None for n in range(10, 18)]
                after = [step(ctl, normal, r0, n) is not None for n in range(18, 30)]
                assert not any(while_erased) and (not any(after[:5])), name
                zero += len(while_erased)
                restore += int(any(after))
                cases.append(dict(start=name, initial_go=any(before), erased_forward=sum(while_erased), restored_go=any(after)))
    forced = (np.column_stack((np.full(3, 112.0), ROWS)).astype(np.float32), np.ones(3, np.float32), 1.0)
    neg = {}
    for color in ((248, 248, 248), (29, 29, 29), (220, 186, 44), (64, 50, 82)):
        rgb = np.full((224, 224, 3), color, np.uint8)
        ctl = create('forward')
        moves = sum((step(ctl, rgb, forced, n) is not None for n in range(10)))
        assert moves == 0
        neg[str(color)] = moves
    controls = {}
    for reason,inp,pwm,age,bgr in (("stale_capture",forced,.39,.21,normal),("speed_zero",forced,0.,.04,normal),
               ("invalid_confidence",(forced[0],np.full(3,np.nan),1.),.39,.04,normal),("invalid_image",forced,.39,.04,normal[:100])):
        ctl = create('forward')
        assert step(ctl, bgr, inp, 0, pwm, age) is None
        controls[reason] = ctl.cause
    report=dict(split=a.split,edge_cases=counts,near_x_mae={k:float(np.mean(v)) if v else None for k,v in errors.items()},
        raw_and_applied_denominators={k:len(v) for k,v in errors.items()},washout=cases,erased_stops=zero,restored_trials=restore,forced_high_confidence_blank=neg,controls=controls)
    report["two_strand_regression"] = fork_regression()
    a.output.write_text(json.dumps(report, indent=2), encoding='utf8')
    print(report, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('kit', 'upload', 'evidence', 'output'):
        p.add_argument(k, type=Path)
    p.add_argument('--split', choices=('val', 'test'), default='test')
    verify(p.parse_args())
