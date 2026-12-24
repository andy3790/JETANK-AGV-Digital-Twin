"""Compare frozen Jetson policies in closed loop on the photographed mat and actual frame times."""
import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import cv2
import numpy as np

@lru_cache(maxsize=1)
def resources(root, kit, model, log, variant):
    sys.path.insert(0, str(Path(root)/'team_tools'))
    from field_trials import MatCamera, PathArc, Inference, trial, recovery_targets, scenario
    from field_recordings import records, timing, load
    from image_follow_data import PRIOR
    from yellow_scenarios import arc_for_direction
    # Research imports may have imported a different deployment. Resolve the measured kit explicitly.
    for name in ('mat_drive','mat_context','image_follow','auto_track'):
        sys.modules.pop(name,None)
    sys.path.insert(0,kit)
    from mat_drive import MatDrive
    assert Path(sys.modules['mat_drive'].__file__).resolve().parent==Path(kit).resolve()
    cv2.setNumThreads(1)
    spec=load(Path(model)/'drive.json')
    profile=load(PRIOR)
    rows=records(log)
    profile['timing_pairs']=timing(rows)[2]
    if (Path(kit)/'drive.json').is_file():spec=load(Path(kit)/'drive.json')
    cfg=dict(spec['steering'],**json.loads(variant))
    if (Path(kit)/'variant.json').is_file():cfg.update(load(Path(kit)/'variant.json'))
    projection=Path(kit)/'projection.json'
    if projection.exists():cfg['ground_projection']=load(projection)
    cam=MatCamera(profile)
    return cam,PathArc(cam.layout['outer_points'],True),profile,MatDrive,cfg,Inference(Path(model)/'road.onnx'),trial,scenario,recovery_targets,arc_for_direction

def simulate(task):
    root,kit,model,log,variant,folder,split,k,sg,pwm,kind=task
    cam,route,profile,controller,cfg,net,trial,scenario,recovery_targets,arc_for_direction=resources(root,kit,model,log,variant)
    from yellow_scenarios import PathArc
    fractions={'nominal':(.05,.40,.74),'development':(.15,.52,.85),'independent':(.26,.63,.94),'confirmation':(.175,.475,.825),'holdout':(.115,.435,.795),'acceptance':(.09,.56,.865),'validation':(.205,.535,.90)}[split]
    at=route.length*fractions[k]
    for shift in range(100):
        along=at+shift*.01*route.length;xy=route.at(along);d=route.tangent(along)
        poses={s:dict(x=float(xy[0]),y=float(xy[1]),yaw=math.atan2(s*d[1],s*d[0])) for s in (-1,1)}
        if all((cam.render(tuple(p.values()))[1]==1).sum()>24 for p in poses.values()):break
    else:raise ValueError('No common visible start')
    pose=poses[sg];targets=[]
    if kind=='merge':
        pose,_=scenario({'reference_map':cam.layout},'merge',sg<0,k,'dev' if split=='development' else 'audit')
        branch=PathArc(cam.layout['branches'][-1],False)
        _,end,_=arc_for_direction(route,branch,sg)
        targets=[(route.at(end+sg*d),sg*route.tangent(end+sg*d),.037) for d in (.23,.33)]
        targets.append(recovery_targets(cam.layout,sg).targets[-1])
        original=pose['yaw'];aim=route.tangent(end+.04*sg)*sg
        change=(math.atan2(aim[1],aim[0])-original+math.pi)%(2*math.pi)-math.pi
        if not cam.render(tuple(pose.values()))[1].any():
            for angle in np.arange(2.,abs(np.degrees(change))+2,2.):
                pose['yaw']=original+float(np.sign(change)*np.radians(angle))
                if (cam.render(tuple(pose.values()))[1][125:]==1).sum()>=240:break
    ctl=controller(cfg);cmds=[]
    def drive(rgb,t,delay):
        logits,turn=net(rgb);ex=np.exp(logits[0]-logits[0].max(axis=0))
        ctl.frame_mask=ex/ex.sum(axis=0);ctl.frame_turn=float(turn.item())
        pair,_=ctl.step(np.ascontiguousarray(rgb[:,:,::-1]),pwm,t+delay,t)
        ch=ctl.choice or {};p=pair or (0.,0.)
        common = ch.get('common_pwm_reduction',0.)
        diff = ch.get('inner_steering_reduction',abs(p[1]-p[0]))
        if pair and 'common_pwm_reduction' not in ch:
            # Reconstruct the old controller's target before the identical final wheel slew limiter.
            turn=ch['turn'];danger=ch['geometric_override'];trim=abs(ch['offset_inner_reduction'])
            edge=ctl.edge_sample[1];risk=max(abs(edge),abs(edge+.14*ctl.drift_rate))
            outer_frac=1.-.12*np.clip((risk-.55)/.40,0.,1.) if danger else 1.
            outer_frac*=1.-.026*np.clip((abs(turn)-.22)/.60,0.,1.)
            floor=.04 if danger else .33
            relative=0. if abs(turn)>.98 else (floor+(1.-floor)*(1.-abs(turn))/(1.+abs(turn)))*(1.-trim)
            common=.5*pwm*(1.+relative)*(1.-outer_frac);diff=pwm*(1.-relative)
        cmds.append([delay,*p,float(common),float(diff),(ctl.observation or {}).get('segment','unknown')])
        return p
    seed={'nominal':33,'development':179,'independent':1501,'confirmation':2407,'holdout':3911,'acceptance':6353,'validation':7907}[split]+97*k
    result=trial(cam,profile,drive,pose.copy(),sg,seed,kind,targets)
    result.pop('bins',None)
    result.update(start=pose,slider=pwm,sign=sg,kind=kind,k=k,seed=seed,commands=cmds,source=Path(kit,'mat_drive.py').name,policy_sha=hashlib.sha256(Path(kit,'mat_drive.py').read_bytes()).hexdigest(),
                  context_sha=hashlib.sha256(Path(kit,'mat_context.py').read_bytes()).hexdigest() if Path(kit,'mat_context.py').exists() else None,
                  settings_sha=hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                  model_sha=hashlib.sha256(Path(model,'road.onnx').read_bytes()).hexdigest(),variant=json.loads(variant),line_width=profile['line_width_m'],route=cam.layout['outer_points'])
    dest=Path(folder)/split/kind/str(pwm)/('%s_%s.json'%(k,sg));dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,separators=(',',':')),encoding='utf8')
    print(split,kind,pwm,k,sg,'lap',result['lap'],'coverage',round(result['coverage'],3),'wrong',result['wrong_branch_entries'],'merge',result['merge_pass'],'time',round(result['samples'][-1][0],1),flush=True)

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    for key in ('root','kit','model','log','out'):arg.add_argument('--'+key,required=True)
    arg.add_argument('--split',default='independent');arg.add_argument('--speeds',nargs='+',type=float,default=[.4,1.])
    arg.add_argument('--kinds',nargs='+',default=['lap','merge']);arg.add_argument('--workers',type=int,default=5)
    arg.add_argument('--variant',default='{}');arg.add_argument('--starts',nargs='+',type=int,default=[0,1,2]);arg.add_argument('--signs',nargs='+',type=int,default=[1,-1])
    a=arg.parse_args()
    tasks=[(a.root,a.kit,a.model,a.log,a.variant,a.out,a.split,k,s,v,kind) for v in a.speeds for kind in a.kinds for k in a.starts for s in a.signs]
    with ProcessPoolExecutor(a.workers) as pool:list(pool.map(simulate,tasks))
if __name__=='__main__':main()
