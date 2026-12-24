import copy
import numpy as np
import pytest
import torch

from jetank_ml.model import SharedModel, save_checkpoint, load_checkpoint, state_hash
from jetank_ml.losses import multitask_loss
from jetank_ml.preprocess import preprocess, probabilities
from jetank_ml.artifacts import merge_heads, export_onnx


def target():
    return {"collision": torch.tensor([[2, 0, 1]]), "collision_valid": torch.tensor([[True, False, False]]),
            "waypoints_m": torch.tensor([[[0.2, 0.0], [float('nan'), float('nan')], [99., 99.]]]), "waypoint_valid": torch.tensor([[True, False, False]]),
            "waypoint_visible": torch.tensor([[1., 0., 0.]]), "waypoint_visible_valid": torch.tensor([[True, True, False]]),
            "road_visible": torch.tensor([[1.]]), "road_visible_valid": torch.tensor([[True]])}


def test_shapes_and_frozen_bn(spec):
    model = SharedModel(spec)
    model.configure("collision")
    initial = state_hash(model.backbone.state_dict())
    model.train()
    assert not model.backbone.training
    assert all(not m.training for m in model.backbone.modules() if isinstance(m, torch.nn.BatchNorm2d))
    out = model(torch.randn(2, 3, 224, 224))
    assert [tuple(x.shape) for x in out] == [(2,3,3),(2,3,2),(2,3),(2,1)]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    out[0].sum().backward()
    optimizer.step()
    assert state_hash(model.backbone.state_dict()) == initial
    assert all(p.grad is None for p in model.backbone.parameters())


def test_joint_only_late_layers(spec):
    model = SharedModel(spec)
    model.configure("joint", 14)
    model.train()
    assert all(not p.requires_grad for p in model.backbone[:14].parameters())
    assert all(p.requires_grad for p in model.backbone[14:].parameters())
    assert not model.backbone.training


def test_missing_and_invisible_labels_do_not_backprop(spec):
    output = (torch.zeros(1,3,3,requires_grad=True), torch.zeros(1,3,2,requires_grad=True), torch.zeros(1,3,requires_grad=True), torch.zeros(1,1,requires_grad=True))
    loss, terms = multitask_loss(output, target(), spec)
    assert torch.isfinite(loss)
    assert float(terms["collision"].detach()) == pytest.approx(np.log(3))
    loss.backward()
    assert torch.count_nonzero(output[0].grad[0,1:]) == 0
    assert output[0].grad[0,0,2] < 0  # unknown is supervised, not treated as missing.
    assert torch.count_nonzero(output[1].grad[0,1:]) == 0
    assert output[2].grad[0,1] > 0  # invisible-point visibility still supervised.
    assert output[2].grad[0,2] == 0


def test_empty_loss_remains_differentiable(spec):
    out = tuple(torch.randn(*s,requires_grad=True) for s in [(1,3,3),(1,3,2),(1,3),(1,1)])
    t = target()
    for k in t:
        if k.endswith("valid"): t[k].fill_(False)
    loss, _ = multitask_loss(out,t,spec)
    assert loss.item() == 0
    loss.backward()
    assert all(torch.count_nonzero(v.grad) == 0 for v in out)


def test_preprocess_and_state_axis(spec):
    rgb = np.zeros((224,224,3),np.uint8); rgb[:,:,0] = 255
    np.testing.assert_array_equal(preprocess(rgb,spec), preprocess(rgb[:,:,::-1],spec,"BGR"))
    with pytest.raises(ValueError): preprocess(np.zeros((616,816,3),np.uint8),spec)
    outs = (np.array([[[8.,0.,0.],[8.,0.,0.],[8.,0.,0.]]]),np.zeros((1,3,2)),np.zeros((1,3)),np.zeros((1,1)))
    p = probabilities(outs)[0]
    assert np.all(p[0,:,0] > .99)
    np.testing.assert_allclose(p.sum(-1),1)


def test_merge_requires_identical_backbone_and_bn(tmp_path,spec):
    model=SharedModel(spec)
    base=tmp_path/'base.pt'; a=tmp_path/'a.pt'; b=tmp_path/'b.pt'
    h=state_hash(model.backbone.state_dict())
    save_checkpoint(base,model,spec,'backbone',initialization='random_TEST_ONLY',trained_tasks=[])
    extra=dict(initialization='random_TEST_ONLY',source_backbone_hash=h,dataset_version='test',split_version='test',metrics={})
    save_checkpoint(a,model,spec,'collision',trained_tasks=['collision'],**extra)
    save_checkpoint(b,model,spec,'road',trained_tasks=['road'],**extra)
    report=merge_heads(base,a,b,tmp_path/'merged.pt',spec)
    assert report['passed'] and max(report['max_absolute_errors'].values()) == 0
    with torch.no_grad(): model.backbone[0][1].running_mean.add_(.01)
    save_checkpoint(b,model,spec,'road',trained_tasks=['road'],**extra)
    with pytest.raises(ValueError,match='different or fine-tuned'): merge_heads(base,a,b,tmp_path/'bad.pt',spec)


def test_onnx_actual_runtime_parity(tmp_path,spec):
    model=SharedModel(spec)
    checkpoint=tmp_path/'base.pt'
    save_checkpoint(checkpoint,model,spec,'backbone',initialization='random_TEST_ONLY',trained_tasks=[])
    with pytest.raises(ValueError,match='merged/joint'): export_onnx(checkpoint,tmp_path/'no.onnx',spec)
    report=export_onnx(checkpoint,tmp_path/'test.onnx',spec,allow_untrained=True)
    assert report['passed']
