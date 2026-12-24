"""Derive registered mat/carpet textures and semantic ink mask from user photos.

No generative images: geometry and annotation remain traceable to photo coordinates.
Broad illumination is removed from the phone photo; folds and fine texture remain.
"""
import json
from pathlib import Path
import numpy as np
from analyze_reference import read_image,write_image
from camera_effects import bilinear
from reference_map import PHOTO_CORNERS,homography,map_layout

ROOT=Path(__file__).resolve().parent


def snap_path(points,ink,closed):
    """Refine a manual route along its normals, preserving branch identity."""
    points=np.array(points);n=len(points);size=ink.shape[0];result=[]
    offsets=np.linspace(-.028,.028,169)
    for i,p in enumerate(points):
        a=points[(i-1)%n] if closed or i>0 else p
        b=points[(i+1)%n] if closed or i<n-1 else p
        tangent=b-a;normal=np.array([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
        candidates=p+offsets[:,None]*normal
        x=np.clip(((candidates[:,0]+.5)*size).astype(int),0,size-1)
        y=np.clip(((.5-candidates[:,1])*size).astype(int),0,size-1)
        active=ink[y,x]
        transitions=np.diff(np.r_[False,active,False].astype(int))
        runs=list(zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)))
        runs=[(lo,hi) for lo,hi in runs if hi-lo>=4]
        if runs:
            lo,hi=min(runs,key=lambda run:abs(offsets[(run[0]+run[1]-1)//2]))
            shift=float((offsets[lo]+offsets[hi-1])/2)
            # A junction is wider than a single stripe: retain the manual branch.
            if offsets[hi-1]-offsets[lo]>.040 and active[len(offsets)//2]:shift=0.
            result.append((p+shift*normal).tolist())
        else:raise ValueError('No printed ink near path vertex %d'%i)
    return result


def corridor(points,n,radius=.04):
    result=np.zeros((n,n),bool)
    pixel=np.array([[(p[0]+.5)*n,(.5-p[1])*n] for p in points])
    for a,b in zip(pixel,pixel[1:]):
        r=radius*n
        x0=max(0,int(min(a[0],b[0])-r-1));x1=min(n,int(max(a[0],b[0])+r+2))
        y0=max(0,int(min(a[1],b[1])-r-1));y1=min(n,int(max(a[1],b[1])+r+2))
        yy,xx=np.mgrid[y0:y1,x0:x1];d=b-a
        t=np.clip(((xx+.5-a[0])*d[0]+(yy+.5-a[1])*d[1])/max(d@d,1e-10),0,1)
        result[y0:y1,x0:x1]|=(xx+.5-a[0]-t*d[0])**2+(yy+.5-a[1]-t*d[1])**2<r*r
    return result


def main():
    out=ROOT/'assets';out.mkdir(exist_ok=True)
    photo=ROOT.parent/'drive-download-20261113T043451Z-1-001'/'20261113_133233.jpg'
    source=read_image(photo).astype(float)/255
    n=1536;y,x=np.mgrid[:n,:n];u=(x+.5)/n;v=(y+.5)/n
    h=np.array(homography([[0,0],[1,0],[1,1],[0,1]],PHOTO_CORNERS)).reshape(3,3)
    q=np.stack([u,v,np.ones_like(u)],-1)@h.T;q=q[...,:2]/q[...,2:]
    rect=bilinear(source,q[...,0]*4,q[...,1]*4)
    lum=rect@np.array([.299,.587,.114]);chroma=rect.max(2)-rect.min(2)
    paper=(lum>.55)&(chroma<.085)&(u>.02)&(u<.98)&(v>.02)&(v<.98)
    # Robust quadratic trend removes the phone's broad illumination falloff.
    grid=np.stack([np.ones_like(u),u-.5,v-.5,(u-.5)**2,(u-.5)*(v-.5),(v-.5)**2],-1)
    valid=paper[::8,::8];design=grid[::8,::8][valid];colors=rect[::8,::8][valid]
    coef=np.linalg.lstsq(design,colors,rcond=None)[0]
    for _ in range(3):
        e=np.linalg.norm(design@coef-colors,axis=1);ok=e<np.quantile(e,.85)
        coef=np.linalg.lstsq(design[ok],colors[ok],rcond=None)[0]
    illumination=np.maximum(grid@coef,.4)
    albedo=np.clip(rect/illumination*.88,0,1)
    # The bag overlaps only the far corner. Replace that external object with
    # neutral paper. No track or coloured marker lies in this corner.
    external=(u>.91)&(v<.20)
    albedo[external]=.88
    layout=map_layout(1.0);outer=layout['outer_points']
    search=corridor(outer+[outer[0]],n)
    for branch in layout['branches']:search|=corridor(branch,n)
    # Glossy folds can raise black ink well above a dark-pixel threshold. Keep
    # neutral highlights within the trace corridor, while rejecting coloured ink.
    ink=search & (lum<.52) & (chroma<.10)
    semantic=np.zeros((n,n),np.uint8)
    semantic[(chroma>.085)&(~external)]=3
    # Central printed logo is a visual distractor, never track.
    semantic[(u>.40)&(u<.59)&(v>.44)&(v<.55)&(lum<.68)]=3
    semantic[ink]=1
    write_image(out/'mat_semantic.png',np.repeat(semantic[...,None],3,axis=2))
    # Low-frequency phone highlights on coloured ink are not diffuse albedo.
    # Retain a reduced fold/grain signal; static colour multipliers are derived
    # from the two matched Jetank views, and do not vary by generated frame.
    calibration=ROOT/'profiles/material_color_v2.json'
    corrections=json.loads(calibration.read_text()) if calibration.exists() else {}
    for name,rule in corrections.get('patches',{}).items():
        if name=='green':mask=(albedo[...,1]>albedo[...,0]+.10)&(albedo[...,1]>albedo[...,2]+.04)&(semantic==3)
        elif name=='purple':mask=(albedo[...,2]>albedo[...,1]+.12)&(albedo[...,0]>albedo[...,1]+.02)&(albedo[...,0]<.55)&(semantic==3)
        else:continue
        values=albedo[mask]
        centre=np.median(values,axis=0)
        values=centre+(values-centre)*rule.get('texture_contrast',1.)
        linear=np.where(values<=.04045,values/12.92,((values+.055)/1.055)**2.4)
        linear*=np.array(rule['linear_rgb_multiplier'])
        albedo[mask]=np.where(linear<=.0031308,12.92*linear,1.055*np.maximum(linear,0)**(1/2.4)-.055)
    # Keep original printing/logo, paper texture and subdued coloured folds.
    write_image(out/'mat_albedo.png',np.clip(albedo,0,1)*255)
    refined={'units':'fraction of map side, origin at centre','method':'manual route normal intersections with photo ink; junction identity retained',
             'outer_points':snap_path(outer,ink,True),
             'branches':[snap_path(b,ink,False) for b in layout['branches']]}
    (out/'reference_paths.json').write_text(json.dumps(refined,indent=2)+'\n')
    relief=np.clip(np.mean(rect/illumination,axis=2),.70,1.08)
    relief[~paper]=1.0
    write_image(out/'mat_relief.png',np.repeat(((relief-.70)/.38)[...,None],3,axis=2)*255)
    # Ground-only carpet patch in the same phone image; no furniture or mat.
    carpet=source[1200:2080,3000:3720]
    cy,cx=np.mgrid[:720,:720]
    carpet=bilinear(carpet,cx,cy*879/719)
    mean=carpet.mean((0,1));carpet=np.clip(carpet/mean*.48,0,1)
    # Mirroring makes the opposite tile edges continuous without synthesized pixels.
    tile=np.concatenate([carpet,carpet[:,::-1]],axis=1)
    tile=np.concatenate([tile,tile[::-1]],axis=0)
    write_image(out/'carpet_albedo.png',tile*255)
    report={'source':str(photo.relative_to(ROOT.parent)),'texture_resolution':[n,n],
            'mat_transform':'photo corner homography; broad quadratic illumination removal; retained folds/printing',
            'replaced_bag_uv_region':{'u':[.91,1.0],'v':[0,.20]},
            'carpet_source_roi_original_px':[3000,1200,3720,2080],
            'carpet_tiling':'mirrored 2x2 crop; physical repeat 0.72 m',
            'semantic_policy':'dark ink within manually traced track corridors; colour blocks/logo class 3; floor class 0',
            'track_fraction':float(ink.mean()),'material_corrections':corrections,
            'path_refinement':refined['method'],
            'limitations':'Photographic texture retains some shading. Bump is visual only; ground remains planar.'}
    (out/'provenance.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
