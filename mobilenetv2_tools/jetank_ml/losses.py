import torch
from torch.nn import functional as F
from .common import coordinate_key, coordinate_unit


def masked_mean(values, mask):
    mask = mask.bool()
    return values[mask].mean() if mask.any() else values.sum() * 0.0


def multitask_loss(outputs, target, spec, task="joint"):
    c, xy, vis, road = outputs
    zero = sum(o.sum() * 0 for o in outputs)
    losses = {name: zero for name in ("collision", "waypoints", "waypoint_visible", "road_visible")}
    if task in ("collision", "joint"):
        mask = target["collision_valid"].bool()
        if mask.any():
            losses["collision"] = F.cross_entropy(c[mask], target["collision"][mask], reduction="mean")
    if task in ("road", "joint"):
        mask = target["waypoint_valid"].bool() & target["waypoint_visible_valid"].bool() & target["waypoint_visible"].bool()
        if mask.any():
            scale = spec["training"]["coordinate_scale_" + coordinate_unit(spec)]
            # Mean over valid points, with the two coordinate components averaged per point.
            losses["waypoints"] = F.smooth_l1_loss(xy[mask] / scale, target[coordinate_key(spec)][mask] / scale, reduction="none").mean(-1).mean()
        mask = target["waypoint_visible_valid"].bool()
        if mask.any():
            losses["waypoint_visible"] = F.binary_cross_entropy_with_logits(vis[mask], target["waypoint_visible"][mask])
        mask = target["road_visible_valid"].bool()
        if mask.any():
            losses["road_visible"] = F.binary_cross_entropy_with_logits(road[mask], target["road_visible"][mask])
    total = sum(spec["training"]["loss_weights"][i] * loss for i, loss in enumerate(losses.values()))
    return total, losses
