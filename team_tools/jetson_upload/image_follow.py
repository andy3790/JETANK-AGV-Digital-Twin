"""Image-space road following for the original mat. All steering inputs come from the current RGB."""
import cv2
import numpy as np
from auto_track import image_stripe, trace_stripe


def edge_pigment(bgr, path, pigment_model=None):
    """A short side-border mark needs the pigment of the black tape on the original mat."""
    xs = np.rint([p[0] for p in path]).astype(int)
    ys = np.array([p[1] for p in path], dtype=int)
    blue, green, red = bgr[ys,xs].astype(np.float32).T
    if pigment_model is not None:
        features = np.stack(((blue-green)/(green+16), (red-green)/(green+16), (blue-red)/(red+16)), axis=1)
        score = features @ np.asarray(pigment_model["weights"]) + pigment_model["bias"]
        purple_ink = (score>pigment_model["cutoff"]) & (blue-green>8)
        if np.mean(purple_ink)>=.70:
            return False
    # A bright grey seam can get a mask response even though it has only a floor
    # boundary. Viewed away from the sensor edge, tape has brighter flanks on both sides.
    short = np.hypot(np.ptp(xs), np.ptp(ys)) <= bgr.shape[0] / 3.
    if short and np.median(.114*blue+.587*green+.299*red)>=95 and not bright_stripe(bgr,path):
        return False
    if not (xs.max() <= 6 or xs.min() >= 217) or np.ptp(ys) > 50:
        return True
    purple = (blue + red - 2*green)/(blue + green + red + 24.)
    # Rounded-up 99.5th percentile on 2,036 labelled training views near either border.
    return not (np.median(purple) > .131 and np.median(blue-green) > 12 and np.median(red-green) > 0)


def bright_stripe(bgr, path):
    xy = np.asarray(path,dtype=float)
    direction = np.gradient(xy,axis=0)
    normal = np.column_stack((-direction[:,1],direction[:,0]))
    normal /= np.maximum(1,np.linalg.norm(normal,axis=1,keepdims=True))
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),(9,9),2).astype(np.float32)
    x,y = np.rint(xy).astype(int).T
    core = gray[y,x]
    one_sided = 0
    for radius in (8,15,24,36):
        a = np.rint(xy+radius*normal).astype(int)
        b = np.rint(xy-radius*normal).astype(int)
        valid = ((a>=0)&(a<224)&(b>=0)&(b<224)).all(axis=1)
        if valid.sum()<max(3,len(path)//2):
            continue
        lo,hi = a[valid],b[valid]
        first = gray[lo[:,1],lo[:,0]]
        second = gray[hi[:,1],hi[:,0]]
        base = np.maximum(core[valid],50.)
        if np.median((np.minimum(first,second)-core[valid])/base) >= .16:
            return True
        # Veto a one-sided step only if the same flank stays bright at multiple widths.
        for side,other,sign in ((first,second,1),(second,first,-1)):
            if np.median((side-core[valid])/base)>=.20 and np.median((other-core[valid])/base)<.16:
                one_sided += sign
                break
    return abs(one_sided)<2


def visible_path(bgr, probs, previous, threshold, pigment_model=None, strength=None):
    if probs is None or probs.shape != (3,56,56) or not np.isfinite(probs).all():
        return [], "invalid_mask"
    path = trace_stripe(bgr, probs, previous, threshold, strength)
    if path:
        # Continue an already identified stripe up to the near edge when the model
        # loses part of its width. At a fork only extend from a matching local tangent.
        if 136 <= path[0][1] < 216 and len(path) >= 3:
            raw = trace_stripe(bgr, previous=path, strength=strength)
            guide = dict((y,x) for x,y in path)
            anchor = path[0][1]
            overlap = [(x,y) for x,y in raw if y in guide and anchor-30 <= y <= anchor]
            extension = [(x,y) for x,y in raw if y>anchor]
            if extension and len(overlap)>=3 and max(abs(x-guide[y]) for x,y in overlap)<=9:
                path = extension + path
        return (path, "stripe") if edge_pigment(bgr,path,pigment_model) else ([], "unconfirmed_ink")
    # At an acute join the visible strip can be nearly horizontal, or only enter a corner
    # of the frame. Require both semantic support and actual local dark pigment.
    support = np.maximum(probs[1],probs[2])
    foreground = cv2.resize(support,(224,224)) >= threshold
    dark = image_stripe(bgr) if strength is None else strength
    ink = ((dark >= 8) & foreground).astype(np.uint8)
    ink[:56] = 0
    n, parts, stats, _ = cv2.connectedComponentsWithStats(ink)
    options = []
    for i in range(1,n):
        left,top,width,height,area = stats[i]
        corner = (left <= 2 or left+width >= 222) and top+height >= 201
        tip = corner and top+height >= 221 and (left <= 1 or left+width >= 223)
        min_length = 5 if tip else 9 if corner else 21
        min_area = 8 if tip else 23 if corner else 45
        if area < min_area or top+height < 90 or max(width,height)<min_length or min(width,height)<(2 if tip else 3):
            continue
        y,x = np.where(parts==i)
        pinhole = tip and (area < 35 or max(width,height)<11)
        if pinhole:
            # At the sensor corner only the inboard side of the pigment is visible.
            # Require high current-frame probability and a brighter inboard flank.
            inward = np.clip(x+(12 if left<112 else -12),0,223)
            gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
            contrast = np.median(gray[y,inward].astype(float)-gray[y,x])
            # A colored mat can have little luminance separation from neutral black ink.
            # Require a saturated adjacent surface and high current semantic support.
            core=bgr[y,x].astype(np.int16)
            adjacent=bgr[y,inward].astype(np.int16)
            chromatic=(np.ptp(adjacent,axis=1)>55)&(np.ptp(core,axis=1)<28)
            color_evidence=(np.mean(chromatic)>=.65 and np.median(np.max(abs(adjacent-core),axis=1))>=50
                            and support[y//4,x//4].max()>=.95)
            if support[y//4,x//4].max()<.91 or (contrast<28 and not color_evidence) or np.median(dark[y,x])<25:
                continue
        if np.percentile(dark[y,x],65)<(12 if corner else 16):
            continue
        if corner and max(width,height)<21 and np.max(support[y//4,x//4])<.82:
            continue
        ys = np.linspace(y.max(),y.min(),min(12,height)).astype(int)
        points = [(float(np.median(x[y==row])),int(row)) for row in ys if np.any(y==row)]
        if len(points)<3:
            continue
        outer = float(np.mean(probs[1,y//4,x//4]))
        score = np.sqrt(area) * (1+outer) + .10*y.max()
        if previous:
            score -= .10*abs(points[0][0] - previous[0][0])
        label = "corner_tip" if pinhole else "edge_tip" if corner and max(width,height)<32 else "edge_or_crosswise"
        if edge_pigment(bgr,points,pigment_model):
            options.append((score,points,label))
    return max(options,key=lambda pair:pair[0])[1:] if options else ([], "track_lost")


def drive_image(ctl, bgr, speed, now):
    turn = getattr(ctl,"frame_turn",None)
    if turn is None or not np.isfinite(turn) or abs(turn)>1.001:
        ctl.stop("invalid_turn")
        return None, "회전 추론 대기"
    path, kind = visible_path(bgr,ctl.frame_mask,ctl.path,ctl.profile["track_probability"],ctl.profile.get("pigment_model"))
    if kind=="corner_tip" and path and turn*(112.-path[0][0])/112.<.48:
        path,kind=[],"unconfirmed_corner"
    if not path:
        ctl.stop(kind)
        return None, "트랙 대기"
    ctl.path = path
    ctl.count = min(3,ctl.count+1)
    ctl.observation = {"path":path,"support":kind,"consecutive":ctl.count,"preview_turn":float(turn)}
    if ctl.count < 3:
        ctl.cause = "reacquire"
        return None, "트랙 확인 {}/3".format(ctl.count)
    # Curvature preview is learned from the same RGB. The optical tangent supplies a
    # local correction and supports driving when a visible strip misses a waypoint row.
    near_x, near_y = path[0]
    far_x, far_y = min(path,key=lambda p:abs(p[1]-(near_y-55)))
    lateral = (112.-near_x)/112.
    slope = (near_x-far_x)/max(12,near_y-far_y)
    lateral = np.sign(lateral)*max(0.,abs(lateral)-.14)
    tangent = float(np.clip(.62*lateral+1.12*slope,-1.,1.))
    mix = ctl.profile.get("optical_mix",.08) if kind=="stripe" else .035
    steering = float(np.clip((1.-mix)*turn + mix*tangent,-1.,1.))
    edge = (112.-near_x)/112.
    # A long strip may legitimately sit near the border on the front-mounted lens.
    # Apply extra turn only on imminent loss, including an outward-moving near end.
    earlier = getattr(ctl,"edge_sample",None)
    outward = 0.
    if earlier is not None and .01 < now-earlier[1] < .16:
        outward = float(np.clip((edge-earlier[0])/(now-earlier[1]),-2.,2.))
    ctl.edge_sample = (edge,now)
    predicted = edge + .07*outward
    if kind in ("edge_tip","corner_tip") or (near_y>170 and steering*edge>0 and abs(predicted)>.89):
        guard = float(np.clip((abs(predicted)-.89)/.10,0.,1.))
        if kind in ("edge_tip","corner_tip"):
            guard = max(.92,guard)
        steering = np.sign(edge)*max(steering*np.sign(edge),guard)
    if abs(steering)<.045:
        steering=0.
    limit = min(ctl.profile.get("comparison_pwm_ceiling",.39),speed)
    fraction = abs(steering)
    # Keep the outer track turning. Slowing only the inside track reduces forward
    # speed in proportion to the bend without suppressing both tracks at a junction.
    floor = ctl.profile.get("inner_fraction",.25)
    inner = limit*(floor + (1.-floor)*(1.-fraction)/(1.+fraction))
    if fraction>.98:
        inner=0.
    target = (inner,limit) if steering>=0 else (limit,inner)
    if ctl.target is not None and ctl.control_time is not None:
        change = max(.015,min(.16,(now-ctl.control_time)*2.6))
        target = np.clip(target,np.asarray(ctl.target)-change,np.asarray(ctl.target)+change)
    ctl.target = np.clip(target,0.,limit).tolist()
    ctl.control_time = now
    ctl.cause = "tracking"
    ctl.choice = {"action":"image_follow","turn":steering,"optical_turn":tangent,"support":kind}
    return tuple(ctl.target),"외곽선 추종"
