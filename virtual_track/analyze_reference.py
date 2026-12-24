"""Reference image measurements. Run with Blender's bundled Python (numpy + OIIO)."""
from pathlib import Path
import collections
import hashlib
import json
import sys
import numpy as np
import OpenImageIO as oiio
from jpeg_profile import inspect_jpeg

ROOT = Path(__file__).resolve().parent


def read_image(path):
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise RuntimeError(oiio.geterror())
    rgb = inp.read_image(format=oiio.UINT8)[...,:3]
    inp.close()
    return rgb


def write_image(path, rgb, quality=95):
    rgb = np.ascontiguousarray(np.clip(np.round(rgb),0,255).astype(np.uint8))
    spec = oiio.ImageSpec(rgb.shape[1],rgb.shape[0],3,oiio.UINT8)
    spec.attribute('compression', 'jpeg:%d'%quality)
    spec.attribute('jpeg:subsampling', '4:2:0')
    spec.attribute('jpeg:com_attributes', 0)
    out = oiio.ImageOutput.create(str(path))
    if not out.open(str(path),spec) or not out.write_image(rgb):
        raise RuntimeError(out.geterror())
    out.close()


def measure(rgb):
    a = rgb.astype(float)
    lum = a @ np.array([.299,.587,.114])
    chroma = a.max(2)-a.min(2)
    white = (lum > 120) & (lum < 248) & (chroma < 35)
    neutral = np.median(a[white],axis=0) if white.sum()>100 else np.median(a.reshape(-1,3),axis=0)
    # Flat-patch high-frequency residual is a proxy, not sensor read-noise calibration.
    dx = abs(lum[1:-1,2:]-lum[1:-1,:-2])
    dy = abs(lum[2:,1:-1]-lum[:-2,1:-1])
    flat = (dx+dy<4) & (lum[1:-1,1:-1]>60) & (lum[1:-1,1:-1]<240)
    residual = (lum[:-2,:-2]-2*lum[:-2,1:-1]+lum[:-2,2:]
                -2*lum[1:-1,:-2]+4*lum[1:-1,1:-1]-2*lum[1:-1,2:]
                +lum[2:,:-2]-2*lum[2:,1:-1]+lum[2:,2:])
    noise = float(np.median(abs(residual[flat]))/.67449/6) if flat.sum() else 0
    # Perpendicular 10%-90% spans across strong monotone grey edges in the lower image.
    widths=[]
    for rows in (lum[60:],lum[60:].T):
        for row in rows[::4]:
            grad = abs(np.diff(row))
            for x in np.where((grad>22) & (grad>=np.roll(grad,1)) & (grad>=np.roll(grad,-1)))[0]:
                if x<6 or x+7>=len(row): continue
                p=row[x-6:x+8]
                lo,hi=np.median(p[:3]),np.median(p[-3:])
                if abs(hi-lo)<80: continue
                z=(p-lo)/(hi-lo)
                if ((np.diff(z)<-.15).sum()>0): continue
                crosses=[]
                for threshold in (.1,.9):
                    ks=np.where((z[:-1]<=threshold)&(z[1:]>threshold))[0]
                    if len(ks)!=1: break
                    k=ks[0]; crosses.append(k+(threshold-z[k])/(z[k+1]-z[k]))
                if len(crosses)==2 and .4<crosses[1]-crosses[0]<8:
                    widths.append(crosses[1]-crosses[0])
    return {'neutral_rgb':neutral.tolist(),'luma_quantiles':np.percentile(lum,[1,5,25,50,75,95,99]).tolist(),
            'flat_noise_sigma_dn':noise,'edge_width_10_90_px':float(np.median(widths)) if widths else None,
            'edge_count':len(widths),'luma_mean':float(lum.mean()),'clipped_fraction':float(((lum<2)|(lum>253)).mean())}


def analyze():
    out=ROOT/'calibration'; out.mkdir(exist_ok=True)
    files=sorted((ROOT.parent/'dataset').rglob('*.jpg'))+sorted((ROOT.parent/'dataset_xy_test').glob('*.jpg'))
    rows=[]; encodings=collections.Counter()
    for path in files:
        enc=inspect_jpeg(path); encodings[json.dumps(enc,sort_keys=True)]+=1
        rows.append({'file':path.relative_to(ROOT.parent).as_posix(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),**measure(read_image(path))})
    dominant=json.loads(encodings.most_common(1)[0][0])
    detected_quality=None
    probe=out/'codec_probe.jpg'
    for quality in range(1,101):
        write_image(probe,np.zeros((224,224,3),np.uint8),quality)
        if inspect_jpeg(probe)['quantization_tables']==dominant['quantization_tables']:
            detected_quality=quality;break
    probe.unlink()
    def med(k): return float(np.median([r[k] for r in rows if r[k] is not None]))
    neutral=np.median([r['neutral_rgb'] for r in rows],axis=0)
    report={'reference_count':len(rows),'encoding_groups':len(encodings),'dominant_encoding_count':encodings.most_common(1)[0][1],
            'jpeg':dominant,'matching_libjpeg_quality':detected_quality,
            'neutral_rgb_median':neutral.tolist(),'neutral_channel_ratio':(neutral/neutral.mean()).tolist(),
            'flat_noise_sigma_dn_median':med('flat_noise_sigma_dn'),'edge_width_10_90_px_median':med('edge_width_10_90_px'),
            'edge_count_total':sum(r['edge_count'] for r in rows),'files':rows,
            'limitations':'Texture/lighting/edge orientation confound these proxies. No intrinsic calibration, exposure, or true sensor noise recovered from JPEGs.'}
    (out/'reference_analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    # Contact sheet: eight images per class, original pixels, no upscaling.
    groups=[files[:50],files[50:100],files[100:]]
    sheet=np.full((3*244,8*224,3),28,np.uint8)
    for j,group in enumerate(groups):
        for i,index in enumerate(np.linspace(0,len(group)-1,8).astype(int)):
            sheet[j*244:j*244+224,i*224:(i+1)*224]=read_image(group[index])
    write_image(out/'real_contact_sheet.jpg',sheet)
    print(json.dumps({k:v for k,v in report.items() if k not in ('files','jpeg')},indent=2))


if __name__=='__main__': analyze()
