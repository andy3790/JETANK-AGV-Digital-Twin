"""Turn final JPEG appearance and outer-route depth/masks into v6 road-only labels."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"mobilenetv2_tools"))
from jetank_ml.common import read_json, file_hash
from jetank_ml.data import base_row, save_manifest, metadata
from jetank_ml.motion import candidates, Trace
from jetank_ml.collision_audit import physical_sweep
sys.path.insert(0,str(ROOT/"virtual_track"))
import geometry

SPEC=read_json(ROOT/"mobilenetv2_tools/configs/contract_motion_v6.json")
# DN in the decoded, display-encoded, 8-bit RGB image. Calibrated only on review/sample.json.
LIMITS=dict(positive_luma=7.,positive_rgb=7.5,negative_luma=3.,negative_rgb=4.,
            background_mad_scale=.65,min_route_pixels=24)


def contrast(rgb,sem,x,y):
    """Compare local tape interior with intact neighboring floor on both available sides."""
    vals=[]
    for yy in range(max(0,y-2),min(224,y+3),2):
        line=sem[yy]==1
        where=np.flatnonzero(line[max(0,x-5):min(224,x+6)])+max(0,x-5)
        if not len(where):
            continue
        center=int(where[np.argmin(abs(where-x))])
        left=right=center
        while left>0 and line[left-1]:
            left-=1
        while right<223 and line[right+1]:
            right+=1
        width=right-left+1
        pad=min(3,width//4)
        tap=rgb[yy,max(left+pad,center-4):min(right-pad,center+4)+1]
        if not len(tap):
            tap=rgb[yy,center:center+1]
        fg=np.median(tap,axis=0)
        sides=[]
        for lo,hi in [(max(0,left-12),max(0,left-2)),(min(224,right+3),min(224,right+13))]:
            keep=~line[lo:hi]
            bg=rgb[yy,lo:hi][keep]
            if len(bg)<3:
                continue
            ref=np.median(bg,axis=0)
            dy=abs(float((ref-fg)@np.array([.2126,.7152,.0722])))
            dc=float(np.sqrt(np.mean((ref-fg)**2)))
            mad=float(np.median(np.abs(bg-ref)))
            edge=left if hi<=left else right
            rim=rgb[yy,max(0,edge-1):min(224,edge+2)]
            rim_delta=float(np.max(np.sqrt(np.mean((rim-ref)**2,axis=1))))
            sides.append((dy,dc,mad,rim_delta,float(np.mean(fg))))
        if sides:
            # One coherent interface suffices when the other meets a junction or image border.
            vals.append(max(sides,key=lambda v:max(v[0],v[1])/(1+.10*v[2])))
    if not vals:
        return None,None
    dy,dc,mad,rim,brightness=map(float,np.median(vals,axis=0))
    lim=LIMITS
    noise=lim["background_mad_scale"]*mad
    if dy>=lim["positive_luma"]+noise or dc>=lim["positive_rgb"]+noise or rim>=13+2*mad:
        visible=True
    elif dy<=lim["negative_luma"] and dc<=lim["negative_rgb"] and rim<5 and brightness>=235:
        visible=False
    else:
        visible=None
    return visible,[round(dy,2),round(dc,2),round(mad,2),round(rim,2)]


def assess(rgb,sem,route,points):
    rgb=np.asarray(rgb,dtype=np.float32)
    statuses=[];values=[]
    for point in points:
        if point is None:
            s,v=False,None
        else:
            x,y=np.clip(np.floor(point),0,223).astype(int)
            s,v=contrast(rgb,sem,int(x),int(y))
        statuses.append(s);values.append(v)
    if any(s is True for s in statuses):
        return statuses,True,values
    if route.sum()<LIMITS["min_route_pixels"]:
        return statuses,False,values
    probes=[]
    for y in range(8,224,10):
        xs=np.flatnonzero(route[y])
        for run in np.split(xs,np.flatnonzero(np.diff(xs)>1)+1):
            if len(run)>=3:
                probes.append(contrast(rgb,sem,int(np.median(run)),y)[0])
                if probes[-1] is True:
                    return statuses,True,values
    road=False if probes and all(v is False for v in probes) else None
    return statuses,road,values


def scene_sweep(pose,objects,motions,traces):
    rad=math.hypot(SPEC["robot"]["length_m"],SPEC["robot"]["width_m"])/2
    evidence=[]
    for j,(motion,tr) in enumerate(zip(motions,traces)):
        contacts=[]
        for i,obj in enumerate(objects):
            obj_radius=obj["radius"] if "radius" in obj else math.hypot(obj["width"],obj["length"])/2
            if math.hypot(obj["x"]-pose["x"],obj["y"]-pose["y"]) <= tr.bound+rad+obj_radius+.001:
                contacts.append({"object_index":i})
        sweep=physical_sweep(pose,objects,SPEC,j,contacts,geometry,tr)
        evidence.append(dict(motion=motion,physical_sweep=sweep))
    return {"collision_geometry":{"candidates":evidence}}


def annotate_files(data,out,files,reviewed):
    rows=[]
    motions=candidates(SPEC,[0.,0.]).tolist()
    objects=read_json(data/"room_obstacles.json")
    traces=[Trace(np.asarray(m),SPEC) for m in motions]
    for f in files:
        s=read_json(f)
        if s["surface"]=="printed" and s["session"].startswith("s") and int(s["session"][1:])>=36:
            assert s["photometry_version"]==2,s["session"]
        evname=None
        for r in s["rows"]:
            if evname!=r["evidence"]:
                evname=r["evidence"]
                with np.load(data/evname) as archive:
                    sem,route=archive["semantic"],archive["route"]
                sweep=scene_sweep(r["pose"],objects,motions,traces)
            with Image.open(data/r["image"]) as im:
                vis,road,values=assess(im.convert("RGB"),sem,route,r["geometric_points"])
            review_num=reviewed.get(r["image_id"])
            if review_num and review_num>=97:
                # Original 224px review: continuous pigment or silhouette at the marked row.
                vis=[p is not None for p in r["geometric_points"]]
                if review_num==98:
                    vis[1]=None
                if any(v is True for v in vis):
                    road=True
            row=base_row(data/r["image"],out,r["image_id"],s["session"],"synthetic",SPEC,"round4_original_224_eevee")
            row.update(annotation_audit=sweep,split=s["split"],motions=motions,ego_state_source="road_only",scenario=r["case"],
                       environment_profile=s["surface"]+"_"+r["condition"],surface=s["surface"],condition=r["condition"],
                       color=s["color"],glossy=s["glossy"],image_seed=r["noise_seed"],pose_id=r["pose_id"],
                       review_number=review_num,layout_seed=s["seed"],lighting_seed=s["lighting"]["seed"],reverse=r["reverse"],
                       pose=r["pose"],evidence=r["evidence"],contrast_y_rgb_mad=values)
            row["labels"].update(waypoints_px=[p if v is True else None for p,v in zip(r["geometric_points"],vis)],
                        waypoint_valid=[v is True for v in vis],waypoint_visible=vis,
                        waypoint_visible_valid=[v is not None for v in vis],
                        road_visible=road,road_visible_valid=road is not None)
            rows.append(row)
    return rows


def build(data,out,include_focus):
    files=sorted(data.glob("s*/session.json"))
    assert len(files)==180
    if include_focus:
        extra=sorted(data.glob("focus*/session.json"))
        assert len(extra)==30
        files=extra
        prior=data/"new.jsonl"
        assert prior.parent.resolve()==out.parent.resolve()
        metadata(prior,SPEC)
    review_file=data.parent/"review/sample.json"
    reviewed={r["id"]:(i+1) for i,r in enumerate(read_json(review_file))}
    rows=[json.loads(line) for line in prior.open(encoding="utf8")] if include_focus else []
    rows.extend(annotate_files(data,out,files,reviewed))
    counts=Counter(r["split"] for r in rows)
    assert counts==dict(train=2160 if include_focus else 1680,val=360,test=360),counts
    assert len({r["image_sha256"] for r in rows})==len(rows)
    save_manifest(out,rows,SPEC,dict(generator="round4_collect.py",limits=LIMITS,
                  image_count=len(rows),split_counts=dict(counts),condition_source="final JPEG, geometry and local evidence"))
    return rows


def combine(old,new,out):
    rows=[]
    seen=set()
    for f in (old,new):
        with f.open(encoding="utf8") as stream:
            for line in stream:
                r=json.loads(line)
                if r["image_sha256"] in seen:
                    continue
                seen.add(r["image_sha256"])
                # Road-only head never consumes repeated ego-motion/collision evidence.
                if f==old:
                    audit=r["annotation_audit"]["collision_geometry"]["candidates"]
                    r["annotation_audit"]={"collision_geometry":{"candidates":[
                        {k:c[k] for k in ("motion","physical_sweep")} for c in audit]}}
                r["labels"]["collision"]=[None]*len(r["motions"])
                r["labels"]["collision_valid"]=[False]*len(r["motions"])
                r["image"]=str((f.parent/r["image"]).resolve())
                r["corpus"]="round3" if f==old else "round4"
                rows.append(r)
    save_manifest(out,rows,SPEC,dict(round3_sha256=file_hash(old),round4_sha256=file_hash(new),
                  original_test_images=sum(r["split"]=="test" and r["corpus"]=="round3" for r in rows)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("data","old","new","combined"):
        p.add_argument(k,type=Path)
    p.add_argument("--include-focus",action="store_true")
    a=p.parse_args();rows=build(a.data,a.new,a.include_focus)
    combine(a.old,a.new,a.combined)
    print(len(rows),Counter(r["split"] for r in rows),flush=True)
