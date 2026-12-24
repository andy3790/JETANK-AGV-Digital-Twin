"""One opt-in rotation with fresh local visual feedback, no navigation inputs."""
import math


PWM = .44
SLOW = .34
TOLERANCE = 4.
BRAKE = 16.
# Effective optical response on this tracked base. A unit gain is used for
# analytical pinhole fixtures. This is not a modification to lens intrinsics.
FIELD_YAW_GAIN = {"LEFT": 1.30, "RIGHT": 1.26}


def specification(side, degrees):
    if side not in ("LEFT", "RIGHT") or type(degrees) is not int or not 15 <= degrees <= 180:
        raise ValueError("pivot side or angle")
    return dict(mode="pivot", side=side, degrees=degrees)


def checked_turn(data):
    if type(data) is not dict or data != specification(data.get("side"), data.get("degrees")):
        raise ValueError("invalid pivot")
    return data


def estimate_seconds(degrees, side="LEFT", include_setup=False):
    """Interpolate top-camera durations. Setup includes launch and rest check."""
    specification(side, degrees)
    short,half,total = (3.25,5.53,10.59) if side=="LEFT" else (3.81,5.95,10.97)
    seconds = short*degrees/90 if degrees<=90 else short+(half-short)*(degrees-90)/90
    return seconds + (total-half if include_setup else 0.)


class Turn:
    """Runs beside the motor lease. A rejected tick can never start another turn."""
    def __init__(self, spec):
        self.target = checked_turn(spec)["degrees"]
        self.sign = 1 if spec["side"] == "RIGHT" else -1
        self.first = self.last = self.index = self.last_motion = None
        self.deadline = self.angle = self.mark = self.count = 0
        self.reason = None
        self.braking = False

    def update(self, index, stamp, observed, now):
        if self.reason:
            return
        self.reason = "gate"
        if (type(index) is not int or index < 3 or
                not all(math.isfinite(x) for x in (stamp, now, observed)) or
                not 0 <= now-stamp < .20):
            return
        value = self.sign*observed
        if self.first is None:
            if abs(value) > .4:
                return
            self.first = self.last_motion = now
        elif (index != self.index+1 or not self.last < stamp or now >= self.deadline
              or stamp-self.last > .18 or abs(value-self.angle) > 1.+85.*(stamp-self.last)):
            return
        self.last, self.index = stamp, index
        self.count += 1
        self.deadline = min(now+.18, stamp+.20, self.first+min(12., 2.+self.target/18.))
        self.angle = value
        if value < self.mark-2.5 or value > self.target+TOLERANCE:
            self.reason = "turn_direction"
            return
        if value > self.mark+1.:
            self.mark, self.last_motion = value, now
        if now-self.last_motion > .65 or now >= self.deadline:
            self.reason = "turn_stalled"
            return
        if value >= self.target-1.5:
            self.reason = "finish"
            return
        self.braking |= value >= self.target-BRAKE
        power = self.sign*(SLOW if self.braking else PWM)
        self.reason = None
        return power, -power


def _polar_grid():
    import numpy as np
    if __package__:
        from .optics import C, S, LAT, FWD, FOCAL, CENTER, H, radius
    else:
        from optics import C, S, LAT, FWD, FOCAL, CENTER, H, radius
    # A rotation in place is a horizontal translation in this polar image.
    angles = np.radians(np.arange(-225,226)/3.)
    distance = np.linspace(.065,.59,123)[:,None]
    right = np.sin(angles)*distance+LAT
    along = np.cos(angles)*distance-FWD
    below,depth = H*C-along*S,H*S+along*C
    size = np.hypot(right,below)
    f = radius(np.arctan2(size,depth))/np.maximum(size,1.e-9)
    u,v = CENTER[0]+right*f*FOCAL[0],CENTER[1]+below*f*FOCAL[1]
    mask = (depth>0)&(u>3)&(v>3)&(u<220)&(v<220)
    return u.astype('f'),v.astype('f'),mask


def stripe_rotation(old,new,edge=False):
    """Measure a curved stripe or paint edge even if it has no trackable corners."""
    import cv2
    import numpy as np
    if not hasattr(stripe_rotation,"grid"):
        stripe_rotation.grid = _polar_grid()
    u,v,mask = stripe_rotation.grid
    def sample(image):
        tile = cv2.remap(image,u,v,cv2.INTER_LINEAR)
        return cv2.GaussianBlur(tile,(5,3),1.).astype("f")
    left,right = sample(old),sample(new)
    # Keep support identical for all hypotheses and require a radial span.
    ok = cv2.erode(mask.astype("uint8"),np.ones((3,5 if edge else 37),"uint8"))
    slope = np.abs(cv2.Sobel(right,cv2.CV_32F,1,0,scale=.125))
    y,x = np.where((ok>0)&(slope>2.0))
    if len(x)<55 or np.ptp(y)<(6 if edge else 10):
        return
    stride = max(1,len(x)//600)
    x,y = x[::stride],y[::stride]
    shifts = np.arange(-15,16)
    diff = left[y[:,None],x[:,None]+shifts]-right[y,x,None]
    error = np.minimum(abs(diff),35.).mean(axis=0)
    if edge:
        # At the white middle of the mat the two distant lines are only
        # visible at the fisheye rim. Compare just the overlapping samples.
        valid = ok[y[:,None],x[:,None]+shifts]>0
        n = valid.sum(axis=0)
        error = (np.minimum(abs(diff),35.)*valid).sum(axis=0)/np.maximum(n,1)
        error[n<max(35,.32*len(x))] = np.inf
        if np.isfinite(error).sum()<10:
            return
    i = int(error.argmin())
    if i==0 or i==30 or error[i]>15 or not np.isfinite(error[i-1:i+2]).all():
        return
    second = error[abs(shifts-shifts[i])>=4].min()
    if not np.isfinite(second) or second-error[i]<max(1.5,.24*error[i]):
        return
    a,b,c = error[i-1:i+2]
    offset = .5*(a-c)/max(a+c-2*b,1.e-5)
    return float((shifts[i]+offset)/3.)


def rotation(old,new):
    delta = _feature_rotation(old,new)
    if delta is None:
        delta = stripe_rotation(old,new)
    return stripe_rotation(old,new,True) if delta is None else delta


def _feature_rotation(old, new):
    """Clockwise chassis rotation in degrees, from stationary ground features."""
    import cv2
    import numpy as np
    if __package__:
        from .optics import ground
    else:
        from optics import ground
    points = cv2.goodFeaturesToTrack(old, 95, .012, 6, blockSize=5)
    if points is None or len(points)<5:
        return None
    params = dict(winSize=(19,19), maxLevel=2)
    later,ok,error = cv2.calcOpticalFlowPyrLK(old,new,points,None,**params)
    if later is None:
        return None
    back,ok2,_ = cv2.calcOpticalFlowPyrLK(new,old,later,None,**params)
    if back is None:
        return None
    valid = ((ok[:,0]>0)&(ok2[:,0]>0)&(error[:,0]<22)
             &(np.linalg.norm((back-points)[:,0],axis=1)<1.4)
             &(later[:,0].min(1)>1)&(later[:,0].max(1)<222))
    if valid.sum()<5:
        return None
    a,b = (ground(pts[valid,0].astype(float)) for pts in (points,later))
    ra,rb = (np.linalg.norm(p,axis=1) for p in (a,b))
    keep = (ra>.075)&(ra<.58)&(abs(ra-rb)<.009)
    if keep.sum()<5:
        return None
    angles = np.degrees(np.arctan2(b[:,0]*a[:,1]-b[:,1]*a[:,0],(a*b).sum(1)))
    median = np.median(angles[keep])
    inliers = keep & (abs(angles-median)<1.2)
    if inliers.sum()<max(5,.6*len(a)) or np.ptp(a[inliers],axis=0).max()<.035:
        return None
    return float(np.median(angles[inliers]))


def observe(cam, done, spec, clock, emit, stable, gain=1.):
    """A single continuous camera stream, including coast after motor stop."""
    import cv2
    checked_turn(spec)
    if not math.isfinite(gain) or not 1. <= gain <= 1.4:
        raise ValueError("turn calibration")
    wanted = spec["degrees"]*(1 if spec["side"]=="RIGHT" else -1)
    previous = last = pts = None
    total = 0.
    skipped = 0
    retry = False
    for i in range(1,801):
        bgr,stamp,frame_pts = cam.read()
        if (not 0 <= clock()-stamp < .20 or bgr.shape != (224,224,3)
                or (last is not None and (frame_pts<=pts or not 0 < stamp-last < .18))):
            return
        gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        if previous is not None:
            delta = rotation(previous,gray)
            if (delta is None and i>3 and not retry and stamp-last<.08
                    and gray.std()>6 and not done.exists()):
                # No command or lease renewal. Match the next capture to the
                # last trusted frame, keeping the original freshness deadline.
                retry = True
                skipped += 1
                pts = frame_pts
                continue
            retry = False
            if delta is None or abs(delta)>1.+85.*(stamp-last):
                import sys
                print("TURN_VISION",i,delta,total,stamp-last,gray.std(),file=sys.stderr)
                return
            if i<=3 and abs(delta)>.4:
                return
            if i>3:
                total += gain*delta
        previous,last,pts = gray,stamp,frame_pts
        if done.exists():
            import sys
            print("TURN_STOP",i,total,done.read_text(),file=sys.stderr)
            if done.read_text()=="finish":
                # Include coast until stationary, never send a second motor command.
                def settled(img):
                    nonlocal previous,total
                    cur = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
                    step = rotation(previous,cur)
                    if step is None or abs(step)>5.:
                        return False
                    previous,total = cur,total+gain*step
                    return abs(wanted-total)<=TOLERANCE
                stable(cam,done,pts,confirm=settled)
            return
        if i>=3:
            emit("PIVOT",stamp,total,i-skipped,flush=True)
