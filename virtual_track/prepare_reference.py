"""Reproducible reference-plane rectification and transparent scale estimate."""
import json
from pathlib import Path
import numpy as np
from reference_map import PHOTO_CORNERS, H_PHOTO_TO_UV, homography, transform, map_layout
from camera_effects import bilinear
from analyze_reference import read_image, write_image

ROOT=Path(__file__).resolve().parent


def main():
    out=ROOT/'calibration';out.mkdir(exist_ok=True)
    photo=ROOT.parent/'drive-download-20261113T043451Z-1-001'/'20261113_133233.jpg'
    source=read_image(photo)
    h=np.asarray(homography([[0,0],[1,0],[1,1],[0,1]],PHOTO_CORNERS)).reshape(3,3)
    yy,xx=np.mgrid[:800,:800]
    uv=np.stack([(xx+.5)/800,(yy+.5)/800,np.ones_like(xx)],-1)
    xy=uv@h.T;xy=xy[...,:2]/xy[...,2:]
    rect=bilinear(source,xy[...,0]*4,xy[...,1]*4)
    write_image(out/'map_rectified_reference.jpg',rect)
    # Side-view photo: lower-left corner is occluded and extrapolated. Use only
    # tread contact points on the floor plane; raised arm points cannot set scale.
    corners2=[[261,300],[594,314],[664,582],[100,565]]
    h2=homography(corners2,[[0,0],[1,0],[1,1],[0,1]])
    tread_contacts=[[512,417],[593,419]]
    contacts=np.array([transform(p,h2) for p in tread_contacts])
    width_fraction=float(np.linalg.norm(contacts[1]-contacts[0]))
    cfg=json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
    estimate=cfg['robot']['width_m']/width_fraction
    report={
        'source_map_photo':photo.name,'source_robot_photo':'20261113_133343.jpg',
        'picking_image_size':[1000,750], 'original_photo_size':[4000,3000],
        'map_corners':PHOTO_CORNERS,'photo_to_square_homography':H_PHOTO_TO_UV,
        'robot_photo_map_corners':corners2,'robot_photo_tread_contacts':tread_contacts,
        'tread_width_fraction_of_map':width_fraction,'assumed_robot_width_m':cfg['robot']['width_m'],
        'computed_map_side_m':estimate,'rounded_config_map_side_m':cfg['track']['map_side_m'],
        'estimate_interval_m':cfg['track']['map_side_estimate_interval_m'],
        'status':'photo_estimate_not_metric_calibration',
        'uncertainty':'Chassis width is itself an estimate; occluded sheet corner and phone perspective/lens/folds add error. Interval is a working range, not a statistical confidence interval.',
        'camera_pose_note':'Raised arm in phone photo does not match all training captures. Default capture height/pitch are a visual fit to 224x224 training images, not derived solely from raised-arm photo.'}
    (out/'map_scale_estimate.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
