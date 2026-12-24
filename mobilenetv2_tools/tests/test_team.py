"""Team release tests use synthetic weight fixtures; no optimizer is executed."""
import copy
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
import pytest
import torch

from jetank_ml.common import ROOT, contract, digest, file_hash, read_json, write_json
from jetank_ml.model import SharedModel, save_checkpoint, load_checkpoint, state_hash
from jetank_ml.motion import candidates
from jetank_ml.team import load_reference, export_head, merge_deliveries, export_study, train_head


@pytest.fixture(scope="module")
def team_fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("team_fixture")
    spec = contract(ROOT / "configs/contract_motion_v6.json")
    write_json(root / "mobilenetv2_tools/configs/contract_motion_v6.json", spec)
    ref = root / "team_tools/reference/release.json"
    ref.parent.mkdir(parents=True)
    model = SharedModel(spec).eval()
    backbone = ref.parent / "shared_backbone_v6.pt"
    # The provenance label is deliberately synthetic in this fixture; never shipped.
    base = save_checkpoint(backbone, model, spec, "backbone", initialization="IMAGENET1K_V2",
                           diagnostic_fixture=True, trained_tasks=[], deployment_ready=False)
    lock = dict(release_id="TEST_ONLY", contract_file="mobilenetv2_tools/configs/contract_motion_v6.json",
                contract_hash=digest(spec), backbone_file="team_tools/reference/shared_backbone_v6.pt",
                backbone_file_sha256=file_hash(backbone), backbone_hash=base["backbone_hash"])
    write_json(ref, lock)
    paths = {}
    for task in ("collision", "road"):
        with torch.no_grad():
            getattr(model, task + "_head").layers[-1].bias.add_(.1) if task == "road" else model.collision_head.scorer[-1].bias.add_(.2)
        path = root / (task + ".pt")
        save_checkpoint(path, model, spec, task, initialization="IMAGENET1K_V2", trained_tasks=[task],
                        source_backbone_hash=base["backbone_hash"], diagnostic_fixture=True, smoke_limited=True,
                        deployment_ready=False, dataset_version="TEST", split_version="TEST", metrics={})
        paths[task] = path
    return root, ref, spec, paths


def test_exchange_only_heads_and_merge_matches_independent_outputs(team_fixture, tmp_path):
    _, ref, spec, paths = team_fixture
    bundles = {}
    for task, path in paths.items():
        bundles[task] = tmp_path / (task + ".zip")
        export_head(path, bundles[task], reference=ref)
        with zipfile.ZipFile(bundles[task]) as z:
            payload = torch.load(io.BytesIO(z.read("head.pt")), map_location="cpu", weights_only=True)
            assert not any(k.startswith("backbone.") for k in payload["head_state"])
    out = tmp_path / "merged.pt"
    assert merge_deliveries(bundles["collision"], bundles["road"], out, ref)["parity"]["passed"]
    model, record = load_checkpoint(out, spec)
    assert record["diagnostic_fixture"] and record["smoke_limited"] and not record["deployment_ready"]
    a, _ = load_checkpoint(paths["collision"])
    b, _ = load_checkpoint(paths["road"])
    image = torch.randn(1,3,224,224)
    motions = torch.from_numpy(candidates(spec,[.08,.4])[None])
    with torch.inference_mode():
        actual, left, right = model(image,motions), a(image,motions), b(image,motions)
    torch.testing.assert_close(actual[0], left[0], rtol=0, atol=0)
    for i in range(1,4): torch.testing.assert_close(actual[i],right[i],rtol=0,atol=0)


def test_delivery_rejects_wrong_task_tampering_and_updated_backbone(team_fixture, tmp_path):
    _, ref, spec, paths = team_fixture
    a,b = tmp_path/"a.zip",tmp_path/"b.zip"
    export_head(paths["collision"],a,reference=ref)
    export_head(paths["road"],b,reference=ref)
    with pytest.raises(ValueError,match="mismatch"):
        merge_deliveries(b,a,tmp_path/"wrong.pt",ref)
    with zipfile.ZipFile(a) as z: contents={n:z.read(n) for n in z.namelist()}
    contents["head.pt"] += b"corruption"
    with zipfile.ZipFile(tmp_path/"bad.zip","w") as z:
        for n,v in contents.items(): z.writestr(n,v)
    with pytest.raises(ValueError,match="fingerprint"):
        merge_deliveries(tmp_path/"bad.zip",b,tmp_path/"bad.pt",ref)
    model,rec=load_checkpoint(paths["collision"])
    with torch.no_grad(): model.backbone[0][1].running_mean.add_(.01)
    save_checkpoint(tmp_path/"changed.pt",model,spec,"collision",initialization="IMAGENET1K_V2",
                    trained_tasks=["collision"],source_backbone_hash=rec["backbone_hash"])
    with pytest.raises(ValueError,match="unchanged backbone"):
        export_head(tmp_path/"changed.pt",tmp_path/"changed.zip",reference=ref)


@pytest.mark.parametrize("task",["collision","road"])
def test_study_onnx_keeps_task_predictions_and_declares_constant_peer(team_fixture,tmp_path,task):
    _,ref,spec,paths=team_fixture
    from jetank_ml.preprocess import preprocess
    sys.path.insert(0,str(ROOT.parent/"virtual_track"))
    from inference_worker import Predictor
    result=export_study(paths[task],tmp_path/"study",ref)
    p=Predictor(result["model"])
    assert p.metadata["single_head_study"]==task and p.metadata["trained_tasks"]==[task]
    assert p.metadata["limitations"] and not p.metadata["deployment_ready"]
    rgb=np.zeros((224,224,3),np.uint8)
    actual,_=p.predict(rgb,[0.,0.])
    model,_=load_checkpoint(paths[task])
    with torch.inference_mode(): expected=model(torch.from_numpy(preprocess(rgb,spec)),torch.from_numpy(candidates(spec,[0.,0.])[None]))
    for i in ([0] if task=="collision" else [1,2,3]):
        np.testing.assert_allclose(actual[i],expected[i].numpy(),atol=2e-5,rtol=2e-4)
    if task=="road": assert np.all(actual[0][0,:,0]>actual[0][0,:,1])
    else: np.testing.assert_allclose(actual[1][0,:,0],112.)


def test_train_wrapper_passes_tuning_without_changing_contract(team_fixture,tmp_path,monkeypatch):
    _,ref,spec,paths=team_fixture
    seen={}
    def fake_train(*args,**kwargs):
        seen.update(kwargs);seen["contract"]=copy.deepcopy(args[3]);Path(args[4]).mkdir()
        return {"candidate":None,"last":"fixture"}
    monkeypatch.setattr("jetank_ml.learning.train",fake_train)
    train_head("road","unused.jsonl",learning_rate=.002,weight_decay=.03,resume_head=paths["road"],
               output=tmp_path/"run",reference=ref)
    assert seen["learning_rate"]==.002 and seen["weight_decay"]==.03
    assert seen["contract"]==spec
    with pytest.raises(ValueError,match="other task"):
        train_head("road","unused",resume_head=paths["collision"],output=tmp_path/"fail",reference=ref)


def test_notebooks_have_no_enabled_actions_and_compile():
    for path in (ROOT.parent/"team_tools/notebooks").glob("*.ipynb"):
        notebook=read_json(path)
        for c in notebook["cells"]:
            if c["cell_type"]!="code": continue
            source="".join(c["source"])
            compile(source,str(path),"exec")
            assert c["execution_count"] is None and not c["outputs"]
            for line in source.splitlines():
                if line.strip().startswith("RUN_") and not line.strip().startswith("RUN_DIRECTORY") and "=" in line:
                    assert "= False" in line, (path,line)


def test_training_bad_parameters_reject_before_any_weight_update(tmp_path):
    from jetank_ml.learning import train
    for extra in ({"epochs":0},{"learning_rate":0},{"weight_decay":float("nan")}):
        with pytest.raises(ValueError):
            train("road","missing.pt","missing.jsonl",{},tmp_path/"never_created",**extra)
    assert not (tmp_path/"never_created").exists()


def test_device_camera_diagnostics_never_construct_motors_and_close(team_fixture,tmp_path,monkeypatch):
    import types
    from jetank_ml import device_check
    _,_,spec,_=team_fixture
    state={"stopped":False,"unobserved":False,"motors":0}
    class Camera:
        @staticmethod
        def instance(**kwargs):return Camera()
        def observe(self,callback,names):callback({"new":np.zeros((224,224,3),np.uint8)})
        def unobserve(self,callback,names):state["unobserved"]=True
        def stop(self):state["stopped"]=True
    def robot():
        state["motors"]+=1
        raise AssertionError("No motor access in diagnostics")
    class Runner:
        def __init__(self,path):self.spec=spec;self.meta={"trained_tasks":["road"],"single_head_study":"road"}
        def __call__(self,image,motions):
            assert image.shape==(1,3,224,224) and motions.shape==(1,16,5)
            return (np.zeros((1,16,3)),np.array([[[112.,y] for y in spec["waypoint_rows_px"]]]),np.ones((1,3)),np.ones((1,1)))
    counter=iter(range(1,20))
    monkeypatch.setattr(device_check.time,"monotonic",lambda:next(counter)*.1)
    monkeypatch.setattr(device_check,"TRTRunner",Runner)
    monkeypatch.setattr(device_check,"probe",lambda:{"test":"mocked"})
    monkeypatch.setitem(sys.modules,"jetbot",types.SimpleNamespace(Camera=Camera,Robot=robot))
    result=device_check.camera_check("fake.engine",tmp_path/"camera",seconds=.25)
    assert result["status"]=="complete" and result["frames"]==1
    assert state==dict(stopped=True,unobserved=True,motors=0)
    assert result["ego_state_source"]=="stationary_test_assumption_not_odometry"


def test_package_roundtrip_detects_payload_corruption(tmp_path):
    sys.path.insert(0,str(ROOT.parent/"team_tools"))
    from build_packages import add
    from verify_package import verify
    path=tmp_path/"package.zip"
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED) as z:
        entry=add(z,"jetank_road/","sample.txt",b"portable input")
        z.writestr("jetank_road/PACKAGE_MANIFEST.json",json.dumps({"role":"road","source_commit":"fixture","files":{"sample.txt":entry}}))
    assert verify(path)["verified"]
    with zipfile.ZipFile(path) as z: content={n:z.read(n) for n in z.namelist()}
    content["jetank_road/sample.txt"]=b"changed"
    with zipfile.ZipFile(tmp_path/"bad.zip","w") as z:
        for n,v in content.items():z.writestr(n,v)
    with pytest.raises(ValueError,match="fingerprint"):verify(tmp_path/"bad.zip")
