"""Validate our exports without third-party packages or Blender."""
import argparse
import ast
import collections
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path
from jpeg_profile import inspect_jpeg, same_encoding
from geometry import initial_pose_clear


def read_png(path):
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n",str(path)
    pos,compressed = 8,bytearray()
    while pos < len(data):
        length = struct.unpack(">I",data[pos:pos+4])[0]
        kind = data[pos+4:pos+8]
        chunk = data[pos+8:pos+8+length]
        crc = struct.unpack(">I",data[pos+8+length:pos+12+length])[0]
        assert crc == zlib.crc32(kind+chunk)&0xffffffff,"PNG CRC: "+str(path)
        if kind == b"IHDR":
            w,h,bit,color,comp,filt,interlace = struct.unpack(">IIBBBBB",chunk)
            assert bit == 8 and color in (0,2) and interlace == 0
            channels = 1 if color == 0 else 3
        if kind == b"IDAT":
            compressed.extend(chunk)
        pos += 12+length
    raw = zlib.decompress(compressed)
    stride = w*channels+1
    assert len(raw) == h*stride
    assert all(raw[i*stride] == 0 for i in range(h)),"Expected our PNG writer's filter 0"
    pixels = b"".join(raw[i*stride+1:(i+1)*stride] for i in range(h))
    return w,h,channels,pixels


def validate(path):
    path = Path(path).resolve()
    manifest = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete","Collection did not complete"
    records = [json.loads(line) for line in (path/"labels.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(records) == manifest["requested_count"] == manifest["summary"]["samples"]
    cfg = manifest["config"]
    asset_count=0
    if cfg.get('appearance',{}).get('mode')=='photo_textured':
        assets=json.loads((path/'asset_manifest.json').read_text(encoding='utf-8'))['assets']
        for entry in assets:
            asset=(path/entry['path']).resolve()
            assert asset.is_relative_to(path),'Asset path escapes dataset'
            assert hashlib.sha256(asset.read_bytes()).hexdigest()==entry['sha256'],'Asset snapshot changed: '+entry['path']
        asset_count=len(assets)
    w,h = cfg["image"]["width"],cfg["image"]["height"]
    ids,groups,layout_splits,hashes = set(),{}, {},collections.Counter()
    for r in records:
        assert r["id"] not in ids
        ids.add(r["id"])
        for key in ("image","track_mask","semantic_mask"):
            file = (path/r["files"][key]).resolve()
            assert file.is_relative_to(path),"Path escapes dataset"
            if key == 'image' and file.suffix.lower() in ('.jpg','.jpeg'):
                encoding=inspect_jpeg(file)
                iw,ih,channels=encoding['width'],encoding['height'],encoding['channels']
                pixels=file.read_bytes()
                if (path/'camera_profile.json').is_file():
                    reference=json.loads((path/'camera_profile.json').read_text(encoding='utf-8'))['reference_encoding']
                else:
                    profile_path=Path(__file__).parent/cfg['jpeg']['reference_profile']
                    reference=json.loads(profile_path.read_text(encoding='utf-8'))['jpeg']
                assert same_encoding(encoding,reference),'JPEG differs from real reference encoding'
            else:
                iw,ih,channels,pixels = read_png(file)
            assert (iw,ih) == (w,h)
            if key == "image":
                assert channels == 3
                hashes[hashlib.sha256(pixels).hexdigest()] += 1
            elif key == "track_mask":
                assert channels == 1 and set(pixels) <= {0,255}
                mask = pixels
            else:
                assert channels == 1 and set(pixels) <= set(range(6))
                assert all((m == 255) == (s == 1) for m,s in zip(mask,pixels)),r["id"]+" mask mismatch"
        count = mask.count(255)
        assert count == r["road_pixels"]
        assert r["road_visible"] == (count >= max(cfg["labels"]["min_track_pixels"],math.ceil(w*h*cfg["labels"]["min_track_fraction"])))
        assert r["blocked"] == (not r["free_paths"]["straight"])
        assert set(r["free_paths"]) == {"left","straight","right"}
        if cfg.get('schema_version',1)>=2 and r['scenario'] in ('left_departure','right_departure'):
            sign=1 if r['scenario']=='left_departure' else -1
            assert r['cross_track_error_m']*sign>cfg['track']['off_track_threshold_m']
            assert r['off_track']
        if cfg.get('schema_version',1)>=2:
            assert r['route_id'] in cfg['track']['routes']
            assert r['camera_response_profile']==cfg['camera_response']['profile']
        if cfg.get('appearance',{}).get('mode')=='photo_textured' and r['scenario']!='manual':
            assert initial_pose_clear(r['pose_world_m_rad'],r['objects'],cfg),r['id']+' starts inside a solid'
        collision_file=path/'legacy'/r['split']/'dataset'/('blocked' if r['blocked'] else 'free')/(r['id']+'.jpg')
        if (path/'legacy').exists():
            assert collision_file.is_file(),'Missing legacy collision export'
            if cfg['image'].get('format')=='JPEG':
                assert collision_file.read_bytes()==(path/r['files']['image']).read_bytes()
        for t in r["targets"].values():
            if t["visible"]:
                u,v = t["uv_px"]
                assert 0 <= u < w and 0 <= v < h and t["in_frame"]
                assert abs(t["xy_normalized"][0]-(2*u/w-1)) < 1e-7
                assert abs(t["xy_normalized"][1]-(2*v/h-1)) < 1e-7
            else:
                assert t["xy_normalized"] is None,"Invisible targets must have masked regression labels"
        if r["legacy_xy"]:
            assert r["road_visible"] and r["targets"]["far"]["visible"]
            jpg = path/r["legacy_xy"]
            assert jpg.read_bytes()[:2] == b"\xff\xd8"
            if cfg['image'].get('format')=='JPEG':
                assert jpg.read_bytes()==(path/r['files']['image']).read_bytes(),'Legacy image was recompressed'
                assert r.get('route_id')==cfg['labels'].get('legacy_route_id','outer')
            fields = jpg.name.split("_")
            assert int(fields[1]) == int((r["targets"]["far"]["xy_normalized"][0]+1)*50)
            assert int(fields[2]) == int((r["targets"]["far"]["xy_normalized"][1]+1)*50)
        if r["files"]["range_depth"]:
            data = (path/r["files"]["range_depth"]).read_bytes()
            assert data[:6] == b"\x93NUMPY"
            major = data[6]
            length = struct.unpack("<H" if major == 1 else "<I",data[8:10 if major==1 else 12])[0]
            offset = 10 if major == 1 else 12
            header = ast.literal_eval(data[offset:offset+length].decode("latin1"))
            assert header["shape"] == (h,w) and header["descr"] == "<f4" and not header["fortran_order"]
            values = data[offset+length:]
            assert len(values) == w*h*4
            assert all(math.isfinite(v[0]) and v[0] >= 0 for v in struct.iter_unpack("<f",values))
        groups.setdefault(r["group_id"],set()).add(r["split"])
        layout_splits.setdefault(r["layout_seed"],set()).add(r["split"])
    assert all(len(s)==1 for s in groups.values()),"Layout variants leak across splits"
    assert all(len(s)==1 for s in layout_splits.values()),"Layout seeds leak across splits"
    result = {"status":"passed","samples":len(records),"groups":len(groups),"splits":dict(collections.Counter(r["split"] for r in records)),
              "scenarios":dict(collections.Counter(r["scenario"] for r in records)),"duplicate_rgb_images":sum(n-1 for n in hashes.values()),
              "jpeg_encoding_matches_real_reference":cfg['image'].get('format')=='JPEG',
              "verified_asset_snapshots":asset_count}
    (path/"validation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset",type=Path)
    print(json.dumps(validate(parser.parse_args().dataset),ensure_ascii=False,indent=2))
