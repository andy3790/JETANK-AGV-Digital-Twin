"""Forward camera to ground rays shared by the mapper and local pivot observer."""
import json
import math
from pathlib import Path

import numpy as np

# Same pixel-centre convention as virtual_track/camera_effects.py. The
# simulator samples u+.5,v+.5. OpenCV remap indexes the centres at u,v.
PROFILE = json.loads(Path(__file__).with_name("lens.json").read_text(encoding="utf8"))
if (PROFILE["projection"]!="opencv_fisheye" or
        PROFILE["intrinsics_reference_size"]!=[224,224]):
    raise ValueError("incompatible floor lens")
FOCAL = np.asarray(PROFILE["intrinsics_px"][:2],float)
CENTER = np.asarray(PROFILE["intrinsics_px"][2:],float)-.5
FISHEYE = tuple(PROFILE["fisheye_coefficients"])
# Keep the KLT gates and motion prior in the simulator's original model.
ODOMETRY_RADIAL = (0.,0.,0.,0.)
PITCH = math.radians(56.20118)
C,S = math.cos(PITCH),math.sin(PITCH)
H = .0962127-.003
FWD,LAT = .1487384,.003786


def radius(theta,radial=FISHEYE):
    """Blender/OpenCV fisheye forward polynomial, in normalized pixels."""
    k1,k2,k3,k4 = radial
    z = theta*theta
    return theta*(1+z*(k1+z*(k2+z*(k3+z*k4))))


def angle(q,radial=FISHEYE):
    """Invert the monotone renderer polynomial on the front camera."""
    q = np.asarray(q,dtype=float)
    if tuple(radial)==ODOMETRY_RADIAL:
        return q
    k1,k2,k3,k4 = radial
    theta = q.copy()
    for _ in range(8):
        z = theta*theta
        slope = 1+z*(3*k1+z*(5*k2+z*(7*k3+9*z*k4)))
        if np.any(slope<=0):
            raise ValueError("non-monotone lens")
        theta -= (radius(theta,radial)-q)/slope
    if not np.isfinite(theta).all() or np.any(theta>=math.radians(89.5)):
        raise ValueError("invalid camera ray")
    return theta


def rays(uv,radial=FISHEYE):
    a,b = ((uv-CENTER)/FOCAL).T
    q = np.hypot(a,b)
    theta = angle(q,radial)
    k = np.divide(np.tan(theta),q,out=np.ones_like(q),where=q>1e-10)
    return np.column_stack((a*k,b*k))


def ground(uv,radial=FISHEYE):
    # The original normalized direction form preserves empirical KLT gates.
    a,b = ((uv-CENTER)/FOCAL).T
    q = np.hypot(a,b)
    theta = angle(q,radial)
    k = np.divide(np.sin(theta),q,out=np.ones_like(q),where=q>1e-10)
    z = np.cos(theta)
    down = S*z+C*b*k
    height = H/np.maximum(.01,down)
    return np.column_stack((height*a*k-LAT,-FWD-height*(C*z-S*b*k)))
