"""Fixed camera response approximation and matched OpenCV-fisheye projection.

The default is a manufacturer-FOV prior, NOT recovered camera intrinsics.
All geometric labels share these exact forward/inverse functions.
"""
import math
import tempfile
from functools import lru_cache
from pathlib import Path
import numpy as np
import OpenImageIO as oiio


def model_from_config(config, cam):
    w,h=config['image']['width'],config['image']['height']
    if cam.get('projection')=='opencv_fisheye':
        cw,ch=cam['capture_width'],cam['capture_height']
        theta=math.radians(cam['diagonal_fov_deg'])/2
        f=math.hypot(cw,ch)/2/theta
        fx,fy=f*w/cw,f*h/ch
        if cam.get('intrinsics_px'):
            fx,fy,cx,cy=cam['intrinsics_px']
        else: cx,cy=w/2,h/2
        return {'projection':'opencv_fisheye','width':w,'height':h,'fx':fx,'fy':fy,'cx':cx,'cy':cy,
                'distortion':cam['fisheye_coefficients'],'calibration_status':cam['calibration_status'],
                'capture_width':cw,'capture_height':ch,'resize':'full_frame_anisotropic',
                'diagonal_fov_prior_deg':cam['diagonal_fov_deg']}
    fx=w/(2*math.tan(math.radians(cam['horizontal_fov_deg'])/2))
    return {'projection':'brown','width':w,'height':h,'fx':fx,'fy':fx,'cx':w/2,'cy':h/2,
            'k1':cam['radial_k1'],'k2':cam['radial_k2'],'overscan':cam['overscan']}


def inverse_coordinates(u,v,model):
    xd,yd=(np.asarray(u)-model['cx'])/model['fx'],(np.asarray(v)-model['cy'])/model['fy']
    if model.get('projection')=='opencv_fisheye':
        rd=np.hypot(xd,yd); theta=rd.copy()
        k1,k2,k3,k4=model['distortion']
        for _ in range(15):
            t2=theta*theta
            f=theta*(1+k1*t2+k2*t2**2+k3*t2**3+k4*t2**4)-rd
            derivative=1+3*k1*t2+5*k2*t2**2+7*k3*t2**3+9*k4*t2**4
            if np.any(derivative<=0): raise ValueError('Non-monotone fisheye calibration')
            theta-=f/derivative
        if np.max(theta)>=math.radians(89.5) or np.min(theta)<-1e-7:
            raise ValueError('This renderer supports a front-facing fisheye field below 179 degrees.')
        scale=np.tan(theta)/np.maximum(rd,1e-12)
        return xd*scale,yd*scale
    x,y=xd.copy(),yd.copy()
    for _ in range(40):
        r2=x*x+y*y; factor=1+model['k1']*r2+model['k2']*r2*r2
        x,y=xd/factor,yd/factor
    r2=x*x+y*y; factor=1+model['k1']*r2+model['k2']*r2*r2
    if not np.isfinite(x).all() or np.max(abs(x*factor-xd))>1e-5 or np.max(abs(y*factor-yd))>1e-5:
        raise ValueError('Lens inverse failed')
    return x,y


@lru_cache(maxsize=8)
def _pixel_rays(projection,w,h,fx,fy,cx,cy,distortion,k1,k2):
    model=dict(projection=projection,width=w,height=h,fx=fx,fy=fy,cx=cx,cy=cy,distortion=distortion,k1=k1,k2=k2)
    u,v=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5)
    x,y=inverse_coordinates(u,v,model)
    x.flags.writeable=False;y.flags.writeable=False
    return x,y


def inverse_pixels(model):
    # Fixed intrinsics recur for every live frame. Reuse exact OpenCV-model rays;
    # this changes no projection, sampling, or ISP arithmetic.
    return _pixel_rays(model.get('projection','brown'),model['width'],model['height'],model['fx'],model['fy'],
                       model['cx'],model['cy'],tuple(model.get('distortion',(0,0,0,0))),model.get('k1',0),model.get('k2',0))


def clear_projection_cache():_pixel_rays.cache_clear()


def render_geometry(model, config, pixel_scale=1.0):
    """Pinhole bounds covering EVERY inverse-fisheye output ray, including corners.

    Scaling changes source sampling density only, never the captured field of view.
    Four guard pixels on each edge cover bilinear filtering and rounding.
    """
    if not 0.25 <= pixel_scale <= 2.0:
        raise ValueError('Source pixel scale must be in [0.25, 2]')
    x,y=inverse_pixels(model)
    rf=min(model['fx'],model['fy'])*config['camera'].get('render_pixels_per_output_pixel',1.0)*pixel_scale
    rw=int(math.ceil((2*float(np.max(abs(x)))*rf+8)/2))*2
    rh=int(math.ceil((2*float(np.max(abs(y)))*rf+8)/2))*2
    if rw*rh>32_000_000 or max(rw,rh)>16384:
        raise ValueError('Fisheye source exceeds the render budget; review calibrated FOV/K/D. No rays were cropped.')
    return dict(model,render_fx=rf,render_width=rw,render_height=rh)


def warp_rgb(raw, model):
    """Display-encoded float RGB 0..1 -> distorted/resized uint8 RGB."""
    x,y=inverse_pixels(model)
    h,w=raw.shape[:2]
    rf=model.get('render_fx',model['fx'])
    sx,sy=rf*x+w/2-.5,rf*y+h/2-.5
    if sx.min()<0 or sy.min()<0 or sx.max()>=w-1 or sy.max()>=h-1:
        raise ValueError('Fisheye output extends outside the source render; use render_geometry().')
    return np.clip(np.round(bilinear(raw,sx,sy)*255),0,255).astype(np.uint8)


def process_camera_rgb(raw, model, config, seed):
    """Shared geometry + ISP path. Input already has Blender's view transform ONCE."""
    clean=warp_rgb(raw,model)
    rgb=sensor_response(clean,config['camera_response'],seed) if 'camera_response' in config else clean
    return clean,rgb


def project_xy(x,y,model):
    r=math.hypot(x,y)
    if model.get('projection')=='opencv_fisheye':
        theta=math.atan(r); t2=theta*theta
        k1,k2,k3,k4=model['distortion']
        scale=theta*(1+k1*t2+k2*t2**2+k3*t2**3+k4*t2**4)/r if r>1e-12 else 1
    else:
        scale=1+model['k1']*r*r+model['k2']*r**4
    return [model['fx']*x*scale+model['cx'],model['fy']*y*scale+model['cy']]


def bilinear(rgb,x,y):
    h,w=rgb.shape[:2]
    x=np.clip(x,0,w-1.00001);y=np.clip(y,0,h-1.00001)
    ix,iy=np.floor(x).astype(int),np.floor(y).astype(int)
    dx,dy=(x-ix)[...,None],(y-iy)[...,None]
    return rgb[iy,ix]*(1-dx)*(1-dy)+rgb[iy,ix+1]*dx*(1-dy)+rgb[iy+1,ix]*(1-dx)*dy+rgb[iy+1,ix+1]*dx*dy


def blur(rgb,sigma):
    if sigma<=0: return rgb.copy()
    radius=max(1,int(math.ceil(sigma*3)))
    weights=np.exp(-np.arange(-radius,radius+1,dtype=float)**2/(2*sigma*sigma));weights/=weights.sum()
    out=rgb
    for axis in (0,1):
        pad=[(0,0)]*3;pad[axis]=(radius,radius)
        padded=np.pad(out,pad,mode='reflect'); result=np.zeros_like(out)
        for i,weight in enumerate(weights):
            sl=[slice(None)]*3;sl[axis]=slice(i,i+out.shape[axis])
            result+=weight*padded[tuple(sl)]
        out=result
    return out


def sensor_response(rgb,settings,seed):
    """RGB in display-encoded 0..255. Effects do not alter label geometry."""
    a=rgb.astype(np.float64)
    h,w=a.shape[:2];y,x=np.mgrid[:h,:w]
    r2=((x+.5-w/2)/(w/2))**2+((y+.5-h/2)/(h/2))**2
    r2/=2
    a=blur(a,settings['center_blur_sigma_px'])
    edge=blur(a,settings['edge_blur_sigma_px'])
    a=a*(1-r2[...,None])+edge*r2[...,None]
    # Small ISP sharpening after resampling/denoise. Same fixed response for every sample.
    a+=settings['sharpen_amount']*(a-blur(a,1.0))
    a=np.clip(a/255,0,1)**settings['tone_gamma']*255
    a=(a-settings['input_black_dn'])*settings['contrast']+settings['black_level_dn']
    a*=2**settings['exposure_ev']
    a*=np.asarray(settings['white_balance_rgb'])[None,None,:]
    a*=1-settings['vignette_strength']*r2[...,None]**1.2
    lum=a @ np.array([.299,.587,.114])
    a=lum[...,None]+settings['saturation']*(a-lum[...,None])
    rng=np.random.default_rng(seed)
    sigma=np.sqrt(settings['read_noise_sigma_dn']**2+settings['shot_noise_dn']*np.maximum(lum,0)/255)
    lnoise=rng.normal(size=(h,w))*sigma
    a+=lnoise[...,None]+rng.normal(0,settings['chroma_noise_sigma_dn'],a.shape)
    return np.clip(np.round(a),0,255).astype(np.uint8)


def write_jpeg(path,rgb,settings):
    rgb=np.ascontiguousarray(rgb,dtype=np.uint8)
    spec=oiio.ImageSpec(rgb.shape[1],rgb.shape[0],3,oiio.UINT8)
    spec.attribute('compression','jpeg:%d'%settings['quality'])
    spec.attribute('jpeg:subsampling',settings['subsampling'])
    spec.attribute('jpeg:com_attributes',0)
    out=oiio.ImageOutput.create(str(path))
    if not out.open(str(path),spec):raise RuntimeError(out.geterror())
    try:
        if not out.write_image(rgb):raise RuntimeError(out.geterror())
    finally:
        out.close()


def jpeg_preview(rgb, settings, scratch):
    """Same OIIO writer as datasets. This Blender's Python bindings lack IOProxy.

    One tiny temporary JPEG is decoded and immediately removed, even on failure.
    No dataset directories, images, labels, masks or depth are produced here.
    """
    import os
    fd,name=tempfile.mkstemp(prefix='jpeg_',suffix='.jpg',dir=str(scratch))
    os.close(fd)
    path=Path(name)
    try:
        write_jpeg(path,rgb,settings)
        source=oiio.ImageInput.open(str(path))
        if source is None:raise RuntimeError(oiio.geterror())
        try:
            decoded=source.read_image(format=oiio.UINT8)
            if decoded is None:raise RuntimeError(source.geterror())
            return np.ascontiguousarray(decoded[...,:3]),'JPEG ON · OIIO temp codec'
        finally:source.close()
    finally:path.unlink(missing_ok=True)
