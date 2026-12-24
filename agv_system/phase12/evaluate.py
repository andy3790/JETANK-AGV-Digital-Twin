"""Motor-free field estimator and reconstruction scorecard. PC with 7B on PYTHONPATH."""
from argparse import ArgumentParser
from ast import literal_eval
from bisect import bisect_left
import json
from math import hypot
from pathlib import Path
from statistics import median
import numpy as np

from .approach import FrontTrip
from .course import plan
from .field_audit import audit
from .mat import estimate
from .session import Mission


def load(path):
    return json.loads(path.read_bytes())


def trace(folder, tag):
    evidence = audit(folder,tag)
    if not evidence['arrived']:
        raise ValueError(tag)
    records = (folder/'edge'/(tag+'-motor.log')).read_text().splitlines()
    def series(key):
        row, = [s for s in records if s.startswith(key+' ')]
        return literal_eval(row[len(key)+1:])
    commands = series('TRACE')[1:-1]
    steps = series('PROFILE')
    spec = plan(evidence['goal'])
    trip = FrontTrip(evidence['goal'],evidence['cruise'])
    samples = []
    for (i,cap,color,arm,stamp),cmd in zip(steps,commands,strict=True):
        if trip.observe(stamp,color,arm) != 'seen' or cmd[2] != i:
            raise ValueError('inconsistent trace')
        trip.applied(cmd[5:7])
        if i%5 == 0:
            poses = [estimate(spec,0,trip.s,trip.s),
                     estimate(spec,trip.index,trip.s,trip.s-trip.origin)]
            samples.append((stamp-commands[0][4],*poses))
    return evidence,samples


def missing(samples):
    # Real capture cadence. Drop only the telemetry updates during the injected interval.
    m = Mission('telemetry',0,True)
    m.phase = 'driving'
    first = recovered = None
    for t,_,pose in samples:
        if not 5 <= t < 6.2:
            m.pose, m.pose_stamp = pose,t
        if t < 5:
            continue
        visible = m.report(t)['pose'] is not None
        if first is None and not visible:
            first = t
        if first is not None and visible:
            recovered = t
            break
    if first is None or recovered is None:
        raise ValueError('failed stale/recovery scenario')
    return dict(hidden_after_s=round(first-5,3),resume_after_s=round(recovered-6.2,3),
                hidden_s=round(recovered-first,3))


def score(folder, tag):
    evidence,samples = trace(folder,tag)
    rows = [json.loads(line) for line in (folder/(tag+'.jsonl')).read_text().splitlines()]
    times = [r[0] for r in rows]
    start = [median(r[2][i] for r in rows[:10]) for i in (0,1)]
    def moved(p):
        # Launch is northbound. Lateral jitter from the two track blobs is not motion.
        return p and start[1]-p[1] > 7
    onset = next(a[0] for a,b in zip(rows,rows[1:]) if moved(a[2]) and moved(b[2]))
    errors = []
    gaps = []
    begin = None
    for t,_,p in rows:
        if p is None and begin is None:
            begin = t
        elif p and begin is not None:
            gaps.append(round(t-begin,3))
            begin = None
    for dt,pwm,corrected in samples:
        t = onset+dt
        i = bisect_left(times,t)
        j = min((j for j in (i-1,i) if 0<=j<len(times)),key=lambda j:abs(t-times[j]))
        p = rows[j][2]
        if not p or abs(times[j]-t)>.09:
            continue
        def error(pose):
            if pose is None:
                return None
            x,y,_ = pose['xyh']
            return hypot(285+(x-48)*670/217-p[0],65+(y-40)*540/188-p[1])
        errors.append([error(pwm),error(corrected)])
    result = dict(samples=len(samples),reference=len(errors),speed=evidence['cruise'],
                  reference_gaps_s=gaps,injected=missing(samples),
                  arm_conflicts=[k for k in ('green','red') if evidence['route'][k]['observed']
                                 and not evidence['route'][k]['overhead_match']])
    common = [pair for pair in errors if None not in pair]
    def stats(xs):
        return dict(n=len(xs),mean_px=round(float(np.mean(xs)),2),
                    p95_px=round(float(np.percentile(xs,95)),2))
    for i,key in enumerate(('pwm','landmark')):
        result[key] = stats([row[i] for row in common])
    result['all_landmark'] = stats([b for a,b in errors if b is not None])
    return result,common


def continuity(spans):
    """Score only within the independent reference's measurement interval."""
    returns = []
    open_loss = None
    for i,span in enumerate(spans):
        if span['valid']:
            continue
        if i+1 < len(spans):
            returns.append(round(spans[i+1]['start_log_s']-span['start_log_s'],3))
        else:
            open_loss = round(span['end_log_s']-span['start_log_s'],3)
    return dict(reacquired_s=returns,unrecovered_at_least_s=open_loss)


def reconstruction(folder):
    from virtual_track.reconstruction.geometry._projection import pixels_to_body,_body_to_pixels
    uv = np.indices((224,224)).reshape(2,-1).T
    ground,valid = pixels_to_body(uv)
    error = np.linalg.norm(_body_to_pixels(ground[valid])-uv[valid],axis=1)
    if valid.sum()==0 or error.max()>1e-6:
        raise ValueError('projection')
    result = dict(fisheye=dict(valid=int(valid.sum()),total=len(uv),roundtrip_max_px=float(error.max())),
                  recordings={},overhead={})
    for name in load(folder/'floor/summary.json')['sessions']:
        a = load(folder/'floor'/name/'summary.json')
        spans = a['pose_spans']
        result['recordings'][name] = dict(frames=a['frames'],pixels=a['observed_pixels'],
            valid=sum(s['n'] for s in spans if s['value']),road=a['rates']['road'],
            corrections=a['corrections'],lost=[dict(first=s['first'],
            seconds=round(s['end_s']-s['start_s'],3),recovered=s != spans[-1])
            for s in spans if not s['value']])
    for key,val in load(folder/'independent/summary.json')['trials'].items():
        result['overhead'][key] = {}
        for name,a in val['nominal']['method'].items():
            summary = {k:a[k] for k in ('n','missing','mean_W','p95_W')}
            summary.update(continuity(a['spans']))
            result['overhead'][key][name] = summary
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    data = reconstruction(args.out)
    data['runs'] = {}
    pairs = []
    for tag in ('track07','track08','track09','track10','track11'):
        result,common = score(args.folder,tag)
        data['runs'][tag] = result
        pairs.extend(common)
    data['common'] = dict(n=len(pairs),methods=['pwm','landmark'],
                          mean_px=np.round(np.mean(pairs,axis=0),2).tolist(),
                          p95_px=np.round(np.percentile(pairs,95,axis=0),2).tolist())
    (args.out/'metrics.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    print(data['common'])
    for tag,row in data['runs'].items():
        print(tag,row['samples'],row['reference'],row['pwm'],row['landmark'],row['injected'])


if __name__ == '__main__':
    main()
