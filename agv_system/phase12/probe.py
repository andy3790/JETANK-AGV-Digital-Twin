"""Thirty stationary front observations. No motor module, files or control messages."""
import sys
import time
from pathlib import Path

def main():
    import cv2
    from agv_system.jetson.vision import Camera
    from agv_system.jetson.runtime import NanoModel
    from agv_system.edge import Frame
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "agv_system/phase11"))
    from field_route_choice import attach_route
    from wire import Sender
    cv2.setNumThreads(1)
    policy = NanoModel(root / "jetson9d").new_policy(seconds=time.monotonic)
    route = attach_route(policy,dict(run="probe",red="STRAIGHT",green="STRAIGHT"),clockwise=True)
    tx = Sender(sys.argv[1],"a"*32)
    cam = Camera()
    try:
        for i in range(1,36):
            bgr,t,pts = cam.read()
            lane = policy(Frame("onsite",i,int(t*1000),bgr,pts,t),.75,lambda: int(time.monotonic()*1000))
            tx.push(i,t,bgr,None)
            if i%5==0:
                print("OBS",i,lane.path_ok,lane.pwm,route.event,route.index,route.fault,round(time.monotonic()-t,3))
    finally:
        cam.close()
        tx.active = False


if __name__=="__main__":
    main()
