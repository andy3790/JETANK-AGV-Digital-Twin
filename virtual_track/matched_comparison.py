"""Build real/old/new comparisons using landmark-matched views.

Both simulations optimize XY/yaw; only the new camera uses the shared fitted
height/pitch. Common floor ROI differences include registration and illumination
errors, and are reported on the fitting data, never as driving accuracy.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from analyze_reference import read_image,write_image
from fit_camera_response import regions
from quality_report import draw_label
from jpeg_profile import inspect_jpeg,same_encoding

ROOT=Path(__file__).resolve().parent


def records(folder):
    return {r['id']:r for r in [json.loads(l) for l in (folder/'labels.jsonl').read_text().splitlines()]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--old',type=Path,default=ROOT/'calibration/matched_v1')
    parser.add_argument('--new',type=Path,default=ROOT/'calibration/matched_photo_v2')
    parser.add_argument('--output-prefix',default='matched_comparison_v2')
    parser.add_argument('--heldout',action='store_true')
    args=parser.parse_args();old,new=records(args.old),records(args.new)
    report={'status':'matched_fitting_views_not_held_out_validation','views':[],
            'comparison':'Old and new XY/yaw each fitted to the same manually selected marker corners. New height/pitch shared across two views.',
            'limitations':'Common floor ROI pixel differences include geometry, texture and lighting mismatch. These are fitting-data diagnostics, not measured camera calibration or driving performance.'}
    if args.heldout:
        report.update(status='additional_view_fixed_height_pitch_and_isp',
                      comparison='Height, pitch, material and ISP kept fixed. XY/yaw fitted independently for old/new camera on three visible corners.',
                      limitations='One additional image with three manual corners. XY/yaw are fitted on these corners. Common floor ROI differences include geometry and lighting; not a driving evaluation.')
    cell=448;gap=12;top=46;row_height=cell+36
    sheet=np.full((top+len(new)*row_height+30,3*cell+4*gap,3),24,np.uint8)
    for col,title in enumerate(('REAL JETANK','PREVIOUS RENDER','UPDATED RENDER')):
        draw_label(sheet[:,gap+col*(cell+gap):],15,title)
    for i,(name,r) in enumerate(new.items()):
        real_path=ROOT.parent/r['real_reference'];real=read_image(real_path)
        before=read_image(args.old/old[name]['files']['image']);after=read_image(args.new/r['files']['image'])
        yy=top+i*row_height
        for j,a in enumerate((real,before,after)):
            xx=gap+j*(cell+gap)
            sheet[yy:yy+cell,xx:xx+cell]=np.repeat(np.repeat(a,2,axis=0),2,axis=1)
        draw_label(sheet,yy+cell+8,name+(' VIEW / HEIGHT AND PITCH KEPT FIXED' if args.heldout else ' VIEW / MATCHED MARKER CORNERS'))
        masks=regions(args.new,r,real);stats={}
        for region,mask in masks.items():
            stats[region]={'pixels':int(mask.sum()),'real_median_rgb':np.median(real[mask],0).tolist(),
                           'previous_median_rgb':np.median(before[mask],0).tolist(),
                           'updated_median_rgb':np.median(after[mask],0).tolist(),
                           'previous_mae_dn':float(np.mean(abs(before[mask].astype(float)-real[mask]))),
                           'updated_mae_dn':float(np.mean(abs(after[mask].astype(float)-real[mask])))}
        union=np.logical_or.reduce(list(masks.values()))
        view={'name':name,'real_reference':r['real_reference'],'reference_sha256':hashlib.sha256(real_path.read_bytes()).hexdigest(),
              'marker_corner_rms_old_px':r['landmarks']['old_camera_reprojection_rms_px'],
              'marker_corner_rms_new_px':r['landmarks']['reprojection_rms_px'],
              'common_floor_roi_pixels':int(union.sum()),
              'common_floor_roi_mae_old_dn':float(np.mean(abs(before[union].astype(float)-real[union]))),
              'common_floor_roi_mae_new_dn':float(np.mean(abs(after[union].astype(float)-real[union]))),
              'jpeg_contract_matches_real':same_encoding(inspect_jpeg(real_path),inspect_jpeg(args.new/r['files']['image'])),
              'regions':stats}
        report['views'].append(view)
    draw_label(sheet,sheet.shape[0]-20,('ADDITIONAL VIEW' if args.heldout else 'FITTING VIEWS')+' / NOT A DRIVING ACCURACY SCORE')
    report['mean_floor_roi_mae_old_dn']=float(np.mean([v['common_floor_roi_mae_old_dn'] for v in report['views']]))
    report['mean_floor_roi_mae_new_dn']=float(np.mean([v['common_floor_roi_mae_new_dn'] for v in report['views']]))
    report['corner_rms_old_px']=float(np.sqrt(np.mean([v['marker_corner_rms_old_px']**2 for v in report['views']])))
    report['corner_rms_new_px']=float(np.sqrt(np.mean([v['marker_corner_rms_new_px']**2 for v in report['views']])))
    write_image(ROOT/'calibration'/(args.output_prefix+'.jpg'),sheet)
    (ROOT/'calibration'/(args.output_prefix+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='views'},indent=2))


if __name__=='__main__':main()
