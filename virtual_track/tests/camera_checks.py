"""Run with Blender's bundled Python; validate math and JPEG contract independently."""
import sys
import json
import tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from camera_effects import model_from_config,inverse_pixels,project_xy,sensor_response,write_jpeg
from geometry import load_config
from jpeg_profile import inspect_jpeg,same_encoding
from reference_map import map_layout
from analyze_reference import read_image

cfg=load_config()
model=model_from_config(cfg,cfg['camera'])
for d in ([0,0,0,0],[-.01,.001,0,0]):
    model['distortion']=d
    x,y=inverse_pixels(model)
    for u,v in ((0,0),(223,223),(0,223),(223,0),(112,112),(6,180)):
        assert np.allclose(project_xy(x[v,u],y[v,u],model),[u+.5,v+.5],atol=1e-7)
assert model['fy']>model['fx'], '4:3 input is stretched to square; fx and fy must differ'
rgb=np.full((224,224,3),170,np.uint8)
a=sensor_response(rgb,cfg['camera_response'],123)
assert np.array_equal(a,sensor_response(rgb,cfg['camera_response'],123))
assert not np.array_equal(a,sensor_response(rgb,cfg['camera_response'],124))
assert a.shape==rgb.shape and a.dtype==np.uint8
with tempfile.TemporaryDirectory(dir=ROOT/'calibration') as temp:
    jpg=Path(temp)/'frame.jpg';write_jpeg(jpg,a,cfg['jpeg'])
    ref=json.loads((ROOT/cfg['jpeg']['reference_profile']).read_text(encoding='utf-8'))['jpeg']
    assert same_encoding(inspect_jpeg(jpg),ref)
if cfg['track'].get('path_file'):
    ink=read_image(ROOT/cfg['appearance']['mat_semantic'])[...,0]
    for name,points in map_layout(1.,cfg['track']['path_file'])['routes'].items():
        p=np.array(points)
        dense=np.concatenate([p+(np.roll(p,-1,axis=0)-p)*t for t in np.linspace(0,1,9)])
        x=((dense[:,0]+.5)*ink.shape[1]).astype(int)
        y=((.5-dense[:,1])*ink.shape[0]).astype(int)
        assert np.all(ink[y,x]==1),('route leaves photographic track',name)
print('CAMERA_CHECKS passed: fisheye corners/inverse, anisotropic resize, deterministic sensor response, exact real JPEG quantization/subsampling, dense route/photo-mask alignment')
