import copy
import numpy as np
import pytest
from PIL import Image

from jetank_ml.common import digest, read_jsonl, write_json
from jetank_ml.data import base_row, save_manifest, validate, split_manifests, apply_annotations
from jetank_ml.learning import FrameDataset


def dataset(tmp_path,spec,n=6):
    manifest=tmp_path/'manifest.jsonl'
    rows=[]
    for i in range(n):
        p=tmp_path/(str(i)+'.png')
        Image.fromarray(np.full((224,224,3),i,np.uint8)).save(p)
        r=base_row(p,manifest,str(i),'session'+str(i),'real',spec,'camera1')
        r['labels']['collision']=[2,None,None]
        r['labels']['collision_valid']=[True,False,False]
        rows.append(r)
    return manifest,rows


def test_group_split_and_heldout(tmp_path,spec):
    manifest,rows=dataset(tmp_path,spec)
    rows[0]['obstacle_types']=['heldout']
    rows[0]['obstacle_instances']=['same-object']
    rows[1]['obstacle_instances']=['same-object']
    save_manifest(manifest,rows,spec,{})
    output=tmp_path/'split.jsonl'
    report=split_manifests([manifest],output,spec,heldout_types=['heldout'])
    result=read_jsonl(output)
    assert result[0]['split']==result[1]['split']=='test'
    assert report['counts']['splits']['val']>0 and report['counts']['splits']['train']>0
    assert report['counts']['collision']['unknown']==6


@pytest.mark.parametrize('fault',['invisible','session','duplicate_image','collision_missing','instance'])
def test_invalid_labels_and_leakage(tmp_path,spec,fault):
    manifest,rows=dataset(tmp_path,spec)
    if fault=='invisible':
        rows[0]['calibration_status']='measured'
        rows[0]['labels'].update(waypoints_m=[[.2,0],None,None],waypoint_valid=[True,False,False],waypoint_visible=[False,None,None],waypoint_visible_valid=[True,False,False])
    if fault=='session': rows[1].update(session_id=rows[0]['session_id'],split='test')
    if fault=='duplicate_image': rows[1].update(image=rows[0]['image'],image_sha256=rows[0]['image_sha256'],split='test')
    if fault=='collision_missing': rows[0]['labels']['collision_valid'][0]=False
    if fault=='instance':
        rows[0]['obstacle_instances']=['box1'];rows[1]['obstacle_instances']=['box1'];rows[1]['split']='test'
    save_manifest(manifest,rows,spec,{})
    with pytest.raises(ValueError): validate(manifest,spec)


def test_validation_deterministic_and_missing_mask(tmp_path,spec):
    manifest,rows=dataset(tmp_path,spec)
    rows[0]['split']='val'
    save_manifest(manifest,rows,spec,{})
    ds=FrameDataset(manifest,spec,'val',augment=True)
    a,t,_=ds[0];b,_,_=ds[0]
    np.testing.assert_array_equal(a,b)
    assert t['collision'][0].item()==2 and t['collision_valid'].tolist()==[True,False,False]


def test_annotation_without_calibration_cannot_create_metric_truth(tmp_path,spec):
    manifest,rows=dataset(tmp_path,spec)
    save_manifest(manifest,rows,spec,{})
    annotation=tmp_path/'annotation.json'
    write_json(annotation,dict(contract_hash=digest(spec),annotations=[dict(id='0',image_sha256=rows[0]['image_sha256'],collision=[2,None,None],waypoint_visible=[True,False,None],waypoint_uv_px=[[112,170],None,None],road_visible=True)]))
    output=tmp_path/'annotated.jsonl'
    apply_annotations(manifest,annotation,output,spec)
    row=read_jsonl(output)[0]
    assert row['labels']['waypoint_visible']==[True,False,None]
    assert not any(row['labels']['waypoint_valid'])
    assert row['labels']['waypoints_m']==[None,None,None]
