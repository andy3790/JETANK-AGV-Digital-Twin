"""A straight-only auxiliary task. Never expand a binary target over v6 motions."""
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
import numpy as np
import torch
from torch import nn

from jetank_ml import team
from jetank_ml.common import digest, file_hash, write_json
from jetank_ml.model import state_hash
from jetank_ml.preprocess import preprocess

ARCHIVE = Path(__file__).resolve().parent / "paired/collision_free_dataset.zip"
PREFIX = "collision_free_dataset/"


def image_key(row):
    return PREFIX + "images/" + row["group"] + "_" + row["variant"] + ".png"


def read_image(z, row):
    content = z.read(image_key(row))
    if hashlib.sha256(content).hexdigest() != row["sha256"]:
        raise ValueError("팀 데이터의 사진 해시가 일치하지 않습니다.")
    with Image.open(BytesIO(content)) as im:
        if im.size != (224,224) or im.mode != "RGB" or im.format != "PNG":
            raise ValueError("팀 데이터에는 RGB 224×224 PNG가 필요합니다.")
        return np.array(im)


def inspect_archive(path, verify_pixels=False):
    with ZipFile(path) as z:
        manifest, plan, config = (json.loads(z.read(PREFIX+n+".json")) for n in ("manifest","plan","config"))
        if (manifest["version"] != "paired-simulation-binary-v1" or digest(plan)!=manifest["plan_hash"]
                or digest(config)!=manifest["config_hash"] or plan["collision_label"] !=
                "straight 0.30m swept body including simulator clearance; blocked=0 free=1"):
            raise ValueError("팀 데이터의 규격 또는 라벨 정의가 다릅니다.")
        groups, counts = defaultdict(list), Counter()
        names, hashes = set(), set()
        for r in manifest["rows"]:
            name = image_key(r)
            if (r["split"] not in ("train","val","test") or not r["group"].startswith(r["split"]+"_")
                    or r["variant"] not in ("blocked","clear") or r["collision_target"] != int(r["variant"]=="clear")
                    or r["obstacle_visible"] != (r["variant"]=="blocked")
                    or Path(r["path"]).name != Path(name).name or name in names or r["sha256"] in hashes):
                raise ValueError("중복 또는 불일치하는 이미지·라벨이 있습니다.")
            names.add(name)
            hashes.add(r["sha256"])
            groups[r["group"]].append(r)
            counts[r["split"]] += 1
            if verify_pixels:
                read_image(z,r)
        images = [n for n in z.namelist() if n.endswith(".png")]
        if len(images)!=len(names) or names!=set(images) or not counts["train"] or not counts["val"]:
            raise ValueError("팀 데이터 파일 또는 학습·검증 분할이 누락되었습니다.")
        poses, layouts = set(), set()
        for rows in groups.values():
            if len(rows)!=2 or {r["variant"] for r in rows}!={"blocked","clear"}:
                raise ValueError("통과와 충돌 사진이 한 쌍이 아닙니다.")
            a,b = rows
            if any(a[k]!=b[k] for k in ("layout_seed","frame_seed","pose","camera","split")):
                raise ValueError("한 쌍의 촬영 조건이 다릅니다.")
            poses.add(digest(a["pose"]))
            layouts.add(a["layout_seed"])
        if len(poses)!=len(groups) or len(layouts)!=len(groups):
            raise ValueError("장면 간 중복 자세 또는 레이아웃이 있습니다.")
        info = dict(status=manifest["status"], groups=len(groups), images=dict(counts), definition=plan["collision_label"],
                    sha256=file_hash(path), scope="auxiliary visual initialization only")
        return info, manifest["rows"]


def initialize(output, epochs, batch_size, device, seed, learning_rate, weight_decay, progress):
    if not 1 <= epochs <= 30:
        raise ValueError("사전 학습 에폭은 1~30 사이로 입력하세요.")
    info, rows = inspect_archive(ARCHIVE)
    if info != json.loads(ARCHIVE.with_suffix(".json").read_text(encoding="utf-8")):
        raise ValueError("팀 자료가 배포 당시와 다릅니다.")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
    torch.manual_seed(seed)
    net, _, spec, lock, _ = team.load_reference()
    backbone = net.backbone.eval().to(device)
    # SharedModel loads with every parameter frozen, including this projection.
    visual = net.collision_head.visual.requires_grad_(True)
    before = state_hash(visual.state_dict())
    if any(p.requires_grad for p in backbone.parameters()):
        raise RuntimeError("공통 백본이 고정되지 않았습니다.")
    classifier = nn.Sequential(visual,nn.Linear(spec["heads"]["hidden"],2)).to(device)
    opt = torch.optim.AdamW(classifier.parameters(),lr=learning_rate,weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    history = []
    with ZipFile(ARCHIVE) as z:
        for epoch in range(epochs):
            for split in ("train","val"):
                phase = split=="train"
                classifier.train(phase)
                samples = [r for r in rows if r["split"] == split]
                if phase:
                    rng.shuffle(samples)
                total = 0.
                cm = np.zeros((2,2),dtype=int)
                for start in range(0,len(samples),batch_size):
                    batch = samples[start:start+batch_size]
                    x = np.concatenate([preprocess(read_image(z,r), spec) for r in batch])
                    y = torch.tensor([r["collision_target"] for r in batch],device=device)
                    with torch.no_grad():
                        features = backbone(torch.from_numpy(x).to(device))
                    with torch.set_grad_enabled(phase):
                        scores = classifier(features)
                        loss = nn.functional.cross_entropy(scores,y)
                        if not torch.isfinite(loss):
                            raise ValueError("사전 학습 손실이 발산했습니다. 학습률을 낮추세요.")
                        if phase:
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            opt.step()
                    total += loss.item()*len(batch)
                    np.add.at(cm,(y.cpu().numpy(),scores.argmax(1).cpu().numpy()),1)
                    done = start+len(batch)
                    if progress:
                        progress(epoch+1,split,done,len(samples),total/done,cm)
                history.append(dict(epoch=epoch+1, split=split, loss=total/len(samples), confusion_blocked_clear=cm.tolist()))
    weights = visual.cpu().state_dict()
    if before == state_hash(weights):
        raise RuntimeError("사전 학습에서 영상 특징 가중치가 갱신되지 않았습니다. 학습률을 확인하세요.")
    if state_hash(backbone.state_dict()) != lock["backbone_hash"]:
        raise RuntimeError("사전 학습 중 공통 백본이 변경되었습니다.")
    write_json(output/"paired.json",dict(source=info, epochs=epochs, history=history, device=device,
        seed=seed, batch_size=batch_size, learning_rate=learning_rate, weight_decay=weight_decay,
        backbone_hash=lock["backbone_hash"], original_visual_hash=before, visual_hash=state_hash(weights)))
    return weights
