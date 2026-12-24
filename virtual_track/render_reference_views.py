# SPDX-License-Identifier: GPL-3.0-or-later
"""Render matched camera views for a fair old/new/real comparison."""
import argparse
import json
import math
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from geometry import sample_layout,sample_frame,load_config
from renderer import build_scene,capture


def main():
    argv=sys.argv[sys.argv.index('--')+1:]
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,default=ROOT/'config.json')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--variant',choices=['old','new'],default='new')
    parser.add_argument('--heldout',action='store_true',help='Additional yellow view; do not refit height, pitch or response')
    args=parser.parse_args(argv);cfg=load_config(args.config);cfg['image']['keep_clean_rgb']=True
    report=json.loads((ROOT/'calibration/pose_fit_v2.json').read_text(encoding='utf-8'))
    if args.heldout:
        check=json.loads((ROOT/'calibration/heldout_pose_check_v2.json').read_text(encoding='utf-8'))
        report={'views':[{'name':'yellow','file':check['image'],'uv':check['uv'],'world_xy_m':check['world_xy_m'],
                          'camera_xy_yaw':check['fits']['new']['camera_xy_yaw'],
                          'old_camera_xy_yaw':check['fits']['old']['camera_xy_yaw'],
                          'reprojection_rms_px':check['fits']['new']['rms_px'],
                          'old_camera_reprojection_rms_px':check['fits']['old']['rms_px'],
                          'evaluation':check['limitations']}]}
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    records=[]
    for i,view in enumerate(report['views']):
        frame=sample_frame(cfg,sample_layout(cfg,42),'on_track',100+i)
        frame['objects']=[]
        x,y,yaw=view['old_camera_xy_yaw' if args.variant=='old' else 'camera_xy_yaw']
        cam=cfg['camera']
        frame['pose']={'x':x-cam['forward_offset_m']*math.cos(yaw)+cam['lateral_offset_m']*math.sin(yaw),
                       'y':y-cam['forward_offset_m']*math.sin(yaw)-cam['lateral_offset_m']*math.cos(yaw),'yaw':yaw}
        frame['layout']['illumination_gain']=1.0
        build_scene(frame,cfg)
        record=capture(args.output,view['name'],frame,cfg,legacy=False)
        record['real_reference']=view['file'];record['landmarks']=view
        records.append(record)
        print('MATCHED_VIEW '+view['name'],flush=True)
    (args.output/'labels.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')


if __name__=='__main__':main()
