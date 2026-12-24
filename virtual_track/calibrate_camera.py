"""Optional real-camera fisheye calibration. Requires numpy and opencv-python.

Capture 20+ checkerboard images through the SAME 224x224 Jetank notebook pipeline,
including corners/edges and varied tilts. Produces a separate config; no hardware I/O.
"""
import argparse
import json
from pathlib import Path


def main():
    import cv2
    import numpy as np
    parser=argparse.ArgumentParser()
    parser.add_argument('images',type=Path)
    parser.add_argument('--columns',type=int,default=7,help='Inner corners, not squares')
    parser.add_argument('--rows',type=int,default=5)
    parser.add_argument('--square-mm',type=float,default=20)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'))
    parser.add_argument('--output',type=Path,default=Path('config_calibrated.json'))
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    cfg=json.loads(args.config.read_text(encoding='utf-8'))
    w,h=cfg['image']['width'],cfg['image']['height']
    pattern=(args.columns,args.rows)
    obj=np.zeros((1,pattern[0]*pattern[1],3),np.float64)
    obj[0,:,:2]=np.mgrid[0:pattern[0],0:pattern[1]].T.reshape(-1,2)*args.square_mm/1000
    world,image,accepted=[],[],[]
    criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,100,1e-8)
    for file in sorted(args.images.iterdir()):
        if file.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
        grey=cv2.imread(str(file),cv2.IMREAD_GRAYSCALE)
        if grey is None or grey.shape!=(h,w):
            raise ValueError('Calibration must use unchanged %dx%d camera outputs: %s'%(w,h,file))
        found,corners=cv2.findChessboardCorners(grey,pattern,cv2.CALIB_CB_ADAPTIVE_THRESH+cv2.CALIB_CB_NORMALIZE_IMAGE)
        if found:
            corners=cv2.cornerSubPix(grey,corners,(3,3),(-1,-1),criteria)
            world.append(obj.copy());image.append(corners.astype(np.float64).reshape(1,-1,2));accepted.append(file.name)
    if len(world)<12: raise ValueError('Need at least 12 detected views; collect 20+ varied board poses')
    K=np.eye(3,dtype=np.float64);D=np.zeros((4,1),np.float64)
    flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC+cv2.fisheye.CALIB_FIX_SKEW+cv2.fisheye.CALIB_CHECK_COND
    rms,K,D,rvecs,tvecs=cv2.fisheye.calibrate(world,image,(w,h),K,D,flags=flags,criteria=criteria)
    if not np.isfinite(K).all() or rms>2.0 or min(K[0,0],K[1,1])<=0:
        raise ValueError('Calibration unstable (RMS %.3f px). Use sharper, more varied board views.'%rms)
    cfg['camera'].update(projection='opencv_fisheye',intrinsics_px=[float(K[0,0]),float(K[1,1]),float(K[0,2]),float(K[1,2])],
                         fisheye_coefficients=D.ravel().tolist(),calibration_status='checkerboard_calibrated')
    cfg['camera']['calibration_report']={'rms_px':rms,'views':len(world),'files':accepted,'opencv_version':cv2.__version__}
    args.output.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print('Wrote %s; reprojection RMS %.3f px. Mounting pose and ISP still need separate validation.'%(args.output,rms))


if __name__=='__main__':main()
