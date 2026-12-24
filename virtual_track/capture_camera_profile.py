"""Run ON JETANK to record the actual camera pipeline; never imports Robot/motors.

python3 capture_camera_profile.py --output camera_probe
Stop other programs using the camera first. This opens the CSI camera for 3 seconds.
"""
import argparse
import datetime
import hashlib
import inspect
import json
import time
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path('camera_probe'))
    args=parser.parse_args()
    from jetbot import Camera,bgr8_to_jpeg
    import cv2
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    camera=Camera.instance(width=224,height=224)
    try:
        time.sleep(3)
        attrs={name:getattr(camera,name,None) for name in ('width','height','fps','capture_width','capture_height','sensor_id','sensor_mode','flip_method')}
        pipeline=camera._gst_str() if callable(getattr(camera,'_gst_str',None)) else None
        jpeg=bytes(bgr8_to_jpeg(camera.value))
        (out/'camera_sample.jpg').write_bytes(jpeg)
        try: encoder_source=inspect.getsource(bgr8_to_jpeg)
        except (OSError,TypeError): encoder_source=None
        profile={'captured_at':datetime.datetime.utcnow().isoformat()+'Z','camera_class':type(camera).__name__,
                 'attributes':attrs,'gstreamer_pipeline':pipeline,'opencv_version':cv2.__version__,
                 'encoder_source':encoder_source,'image_shape_hwc':list(camera.value.shape),
                 'image_dtype':str(camera.value.dtype),'jpeg_sha256':hashlib.sha256(jpeg).hexdigest(),
                 'note':'Does not measure intrinsics, mounting height/pitch, exposure/ISP, motor speed or slip.'}
        (out/'camera_runtime.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')
        print(out)
    finally:
        camera.stop()


if __name__=='__main__':main()
