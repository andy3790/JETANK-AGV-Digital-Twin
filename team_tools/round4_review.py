"""Freeze a training-only stratified sample and render unmarked sensor images for visual review."""
import argparse
import json
from pathlib import Path
import random
from PIL import Image,ImageDraw

def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    pools={}
    for f in sorted(a.data.glob("s*/session.json")):
        s=json.loads(f.read_text())
        if s["split"]!="train" or (s["surface"]=="printed" and int(s["session"][1:])>=36):
            continue
        for r in s["rows"]:
            group=r["condition"] if s["surface"]=="printed" else s["surface"]
            pools.setdefault(group,{}).setdefault(r["case"],[]).append(r)
    rng=random.Random(781054)
    select=[]
    for group in ("normal","glare","shadow","combined","dark_reference","dark_cycle"):
        pool=pools[group]
        for values in pool.values():
            rng.shuffle(values)
        keys=list(pool)
        for j in range(12 if group.startswith("dark") else 24):
            key=keys[j%len(keys)]
            while not pool[key]:
                key=rng.choice(keys)
            r=pool[key].pop()
            select.append(dict(group=group,id=r["image_id"],image=r["image"],case=r["case"],
                               points=r["geometric_points"]))
    assert len(set(r["id"] for r in select))==len(select)==120
    (a.out/"sample.json").write_text(json.dumps(select,indent=1))
    for j in range(6):
        canvas=Image.new("RGB",(5*224,4*246),"#e9e5dc")
        draw=ImageDraw.Draw(canvas)
        for k,r in enumerate(select[j*20:j*20+20]):
            x,y=(k%5)*224,(k//5)*246
            with Image.open(a.data/r["image"]) as im:
                canvas.paste(im,(x,y))
            draw.text((x+4,y+227),str(1+j*20+k)+" "+r["id"]+" "+r["case"],fill="#172125")
        canvas.save(a.out/f"review_{j+1}.jpg",quality=95)
if __name__=="__main__":
    main()
