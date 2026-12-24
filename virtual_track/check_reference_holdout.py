"""Check fixed camera height/pitch on an additional, unused yellow-marker view."""
import json
import math
from pathlib import Path
import numpy as np
from reference_map import MARKERS,world
from camera_effects import model_from_config
from fit_reference_pose import projection,optimize

ROOT=Path(__file__).resolve().parent


def main():
    cfg=json.loads((ROOT/'config.json').read_text())
    old=json.loads((ROOT/'profiles/jetank_v1.json').read_text())
    model=model_from_config(cfg,cfg['camera'])
    points=next(np.array([world(p,cfg['track']['map_side_m']) for p in corners]) for name,corners,color in MARKERS if name=='yellow')[[0,1,3]]
    uv=np.array([[115.3,77.0],[197.3,106.3],[49.0,197.0]])
    report={'status':'held_out_height_pitch_check_with_refitted_xy_yaw',
            'image':'dataset_xy_test/xy_070_049_a76186f4-d99f-11f1-86b3-00a5547a39c4.jpg',
            'marker_indices':[0,1,3],'uv':uv.tolist(),'world_xy_m':points.tolist(),'fits':{},
            'limitations':'Three visible manually picked corners in one additional image. Height, pitch and ISP remain fixed. XY/yaw fit on these three corners; this is a limited geometry check, not camera calibration or held-out driving evaluation.'}
    for name,config in [('old',old),('new',cfg)]:
        cam=config['camera']
        def residual(p):return (projection(points,p,cam['height_m'],math.radians(cam['pitch_down_deg']),model)-uv).ravel()
        p=optimize(residual,[.30,-.13,1.7],[-1,-1,-6.3],[1,1,6.3])
        report['fits'][name]={'camera_xy_yaw':p.tolist(),'rms_px':float(np.sqrt(np.mean(residual(p)**2)*2)),
                             'predicted_uv':projection(points,p,cam['height_m'],math.radians(cam['pitch_down_deg']),model).tolist()}
    (ROOT/'calibration/heldout_pose_check_v2.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
