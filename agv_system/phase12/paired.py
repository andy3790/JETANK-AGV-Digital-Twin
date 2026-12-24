"""Field-test evaluation only, run after Qt closes. Persist derived metrics only."""
from . import floor
from .floor import cv2, np
from .closure import CENTER,rotate


def overlap(patches,mask,poses):
    """Measure overlap on rectified pixels using the pre-closure poses.

    Black ink agreement and grey-level errors are evaluated independently of
    the gradient sampler and robust penalty used by the registration.
    """
    source = cv2.erode(mask.astype("uint8"),np.ones((7,7),"uint8"),borderValue=0)
    old = None
    scores = []
    for img,pose in zip(patches,poses):
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        _,s,v = cv2.split(cv2.cvtColor(img,cv2.COLOR_BGR2HSV))
        ink = ((v<110)&(s<100)).astype("uint8")
        if old is not None:
            a,b,prev = old
            delta = rotate(-prev[2])@(pose[:2]-prev[:2])
            rot = rotate(pose[2]-prev[2])
            mat = np.column_stack([rot,CENTER+delta-rot@CENTER])
            def transfer(channel,interpolation=cv2.INTER_NEAREST):
                return cv2.warpAffine(channel,mat,mask.shape[::-1],
                                      flags=interpolation|cv2.WARP_INVERSE_MAP)
            ok = (transfer(source)&source)>0
            warped = transfer(b)
            union = (ink|warped)&ok
            if union.sum()>=120:
                dice = 2.*(ink&warped&ok).sum()/((ink+warped)*ok).sum()
                err = cv2.absdiff(gray,transfer(a,cv2.INTER_LINEAR))
                scores.append([float(dice),float(err[ok].mean())])
        old = gray,ink,pose
    if scores:
        return dict(pairs=len(scores),dice=float(np.mean(scores,axis=0)[0]),
                    mae=float(np.mean(scores,axis=0)[1]))


def compare(frames,live,baseline):
    """Replay the exact accepted frames on a separate frozen module."""
    if not live["raw"] or len(frames)!=len(live["raw"]):
        raise ValueError("no complete live trace")
    output = {}
    for key,radial in (("legacy",floor.ODOMETRY_RADIAL),("lens",floor.FISHEYE)):
        baseline.FISHEYE = radial
        baseline.U,baseline.V,baseline.MASK = baseline.projector(radial)
        model = baseline.Floor()
        for row in frames:
            if not model.add(*row):
                raise ValueError("baseline dropped a frame")
        patches = [row[-1] for row in model.samples]
        other = model.finish(live["direction"])
        np.testing.assert_array_equal(np.array(other["raw"])[:,:2],np.array(live["raw"])[:,:2])
        other["overlap"] = overlap(patches,baseline.MASK,np.array(other["raw"])[:,2:])
        if key=="lens":
            output["live_overlap"] = overlap(patches,baseline.MASK,np.array(live["raw"])[:,2:])
        output[key] = other
    return output
