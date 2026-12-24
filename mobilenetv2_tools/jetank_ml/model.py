import hashlib
import torch
from torch import nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from .common import action_conditioned, digest, pixel_waypoints, require_new


def state_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(tensor.dtype).encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


class SpatialHead(nn.Module):
    def __init__(self, output_size, spec):
        super().__init__()
        channels, hidden = spec["heads"]["channels"], spec["heads"]["hidden"]
        self.layers = nn.Sequential(nn.Conv2d(1280, channels, 1), nn.ReLU(), nn.Flatten(),
                                    nn.Linear(channels * 7 * 7, hidden), nn.ReLU(), nn.Linear(hidden, output_size))

    def forward(self, features):
        return self.layers(features)


class ActionHead(nn.Module):
    """Compress image once; batch the small shared scorer over all motions."""
    def __init__(self, spec):
        super().__init__()
        base = SpatialHead(3, spec)
        self.visual = nn.Sequential(*list(base.layers.children())[:-1])
        self.scorer = nn.Sequential(nn.Linear(spec["heads"]["hidden"] + 5, 64), nn.ReLU(), nn.Linear(64, 3))
        self.register_buffer("normalization", torch.tensor(spec["motion"]["normalization"], dtype=torch.float32))

    def forward(self, features, motions):
        visual = self.visual(features).unsqueeze(1).expand(-1, motions.shape[1], -1)
        return self.scorer(torch.cat((visual, motions / self.normalization), dim=-1))


class SharedModel(nn.Module):
    def __init__(self, spec, pretrained=False):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = mobilenet_v2(weights=weights, width_mult=1.0).features
        self.action_conditioned = action_conditioned(spec)
        self.collision_head = ActionHead(spec) if self.action_conditioned else SpatialHead(9, spec)
        self.pixel_rows = pixel_waypoints(spec)
        self.edge_refiner = None
        self.road_head = SpatialHead(7 if self.pixel_rows else 10, spec)
        if self.pixel_rows:
            self.register_buffer("waypoint_rows", torch.tensor(spec["waypoint_rows_px"], dtype=torch.float32))
        self.configure("frozen")

    def configure(self, task, unfreeze_from=14):
        if task not in ("frozen", "collision", "road", "joint"):
            raise ValueError("Unknown training mode")
        if not 0 <= unfreeze_from < len(self.backbone):
            raise ValueError("unfreeze_from is outside the backbone")
        for i, block in enumerate(self.backbone):
            for p in block.parameters():
                p.requires_grad_(task == "joint" and i >= unfreeze_from)
        for p in self.collision_head.parameters():
            p.requires_grad_(task in ("collision", "joint"))
        for p in self.road_head.parameters():
            p.requires_grad_(task in ("road", "joint"))
        if self.edge_refiner is not None:
            self.edge_refiner.requires_grad_(task in ("road", "joint"))
            self.edge_refiner.train(self.training and task in ("road", "joint"))
        self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        # Keep BN buffers fixed, including joint tuning on the small mixed-domain dataset.
        # eval() does not prevent gradients through the unfrozen late convolution blocks.
        self.backbone.eval()
        if self.edge_refiner is not None and not any(p.requires_grad for p in self.edge_refiner.parameters()):
            self.edge_refiner.eval()
        return self

    def forward(self, image, motions=None):
        if self.action_conditioned and motions is None:
            raise ValueError("v6 requires explicit motion/state inputs")
        if not self.action_conditioned and motions is not None:
            raise ValueError("Legacy image-only model does not accept motion inputs")
        features = self.backbone(image)
        collision = self.collision_head(features, motions) if self.action_conditioned else self.collision_head(features).reshape(-1, 3, 3)
        return collision, *self.road_from_image(image,features)

    def road_from_image(self,image,features=None):
        if features is None:
            features=self.backbone(image)
        outputs=self.road_outputs(features)
        return self.edge_refiner(image,*outputs) if self.edge_refiner is not None else outputs

    def road_outputs(self, features):
        """Decode the road head on live or cached backbone features."""
        road = self.road_head(features)
        if self.pixel_rows:
            # Learn only u; v is the declared row. Public output remains [B,3,2].
            u = torch.sigmoid(road[:, :3]) * 223.0 + 0.5
            xy = torch.stack((u, self.waypoint_rows.expand_as(u)), dim=-1)
            return xy, road[:, 3:6], road[:, 6:7]
        return road[:, :6].reshape(-1, 3, 2), road[:, 6:9], road[:, 9:10]


def save_checkpoint(path, model, spec, kind, **extra):
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    record = {"format": "jetank-checkpoint-v1", "kind": kind, "contract": spec, "contract_hash": digest(spec),
              "backbone_hash": state_hash(model.backbone.state_dict()), "model_hash": state_hash(state),
              "torch_version": str(torch.__version__), "model_state": state}
    if model.edge_refiner is not None:
        record["road_edge_refiner"]=model.edge_refiner.revision
    record.update(extra)
    torch.save(record, path)
    return {k: v for k, v in record.items() if k != "model_state"}


def load_checkpoint(path, spec=None):
    # Restrict the serialized object types; keep the pinned loader dependency updated.
    version = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    if version < (2, 10) or version == (2, 14):
        raise ValueError("Use the tested PyTorch 2.10 environment (or a separately verified patched version) for checkpoint exchange")
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["format"] != "jetank-checkpoint-v1" or digest(record["contract"]) != record["contract_hash"]:
        raise ValueError("Invalid checkpoint contract")
    if spec is not None and digest(spec) != record["contract_hash"]:
        raise ValueError("Checkpoint contract mismatch")
    model = SharedModel(record["contract"])
    if record.get("road_edge_refiner"):
        if record["road_edge_refiner"] not in ("near_border_v1","near_border_v2","near_border_v3"):
            raise ValueError("Unsupported road refinement head")
        from .edge_refiner import EdgeRefiner
        model.edge_refiner=EdgeRefiner(record["road_edge_refiner"])
        model.configure("frozen")
    model.load_state_dict(record["model_state"], strict=True)
    if state_hash(model.backbone.state_dict()) != record["backbone_hash"] or state_hash(model.state_dict()) != record["model_hash"]:
        raise ValueError("Checkpoint weight fingerprint mismatch")
    return model.eval(), record


def init_backbone(path, spec, random_init=False, seed=42):
    require_new(path)
    from pathlib import Path
    # Keep downloaded weights inside the requested artifact directory, not a global cache.
    torch.hub.set_dir(str(Path(path).resolve().parent / "torch_cache"))
    torch.manual_seed(seed)
    model = SharedModel(spec, pretrained=not random_init)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return save_checkpoint(path, model, spec, "backbone", initialization="random_TEST_ONLY" if random_init else "IMAGENET1K_V2", trained_tasks=[], deployment_ready=False)
