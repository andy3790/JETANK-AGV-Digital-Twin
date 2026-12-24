import torch
from jetank_ml.edge_refiner import StripeCenter, edge_crops


def test_edge_crops_use_same_inward_coordinate_for_both_borders():
    image = torch.arange(224.).reshape(1, 1, 1, 224).expand(1, 3, 224, 224)
    left, right = edge_crops(image)
    assert left.shape == right.shape == (3, 72, 80)
    assert left[0, 0, 0] == 0 and right[0, 0, 0] == 223
    assert left[0, 0, -1] == 79 and right[0, 0, -1] == 144


def test_full_stripe_correction_requires_two_visible_sides():
    image = torch.ones(2, 3, 224, 224)
    image[0, :, :, 14:31] = -1
    image[1, :, :, :31] = -1
    x, valid = StripeCenter()(image, torch.full((2, 3), 23.))
    assert valid[0].all() and not valid[1].any()
    torch.testing.assert_close(x[0], torch.full((3,), 22.5), rtol=0., atol=1.5)


def test_frozen_backbone_workflows_also_freeze_the_optional_local_road_head(spec):
    from jetank_ml.edge_refiner import EdgeRefiner
    from jetank_ml.model import SharedModel
    model = SharedModel(spec)
    model.edge_refiner = EdgeRefiner()
    model.configure("collision")
    model.train()
    assert not model.edge_refiner.training
    assert not any(p.requires_grad for p in model.edge_refiner.parameters())
    model.configure("road")
    model.train()
    assert model.edge_refiner.training
    assert all(p.requires_grad for p in model.edge_refiner.parameters())
