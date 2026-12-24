"""Architecture/geometry checks only: no training or optimizer steps."""
import copy
import sys
import numpy as np
import pytest
import torch

from jetank_ml.common import ROOT, contract, output_shapes, validate_contract
from jetank_ml.motion import candidates, Trace, validate
from jetank_ml.model import SharedModel, state_hash
from jetank_ml.collision_audit import collision_diagnostics
from jetank_ml.data import simulator_module, collision_label


@pytest.fixture
def motion_spec():
    return contract(ROOT / "configs/contract_motion_v6.json")


def diagnose(spec, objects, state=(0., 0.), cloud=None):
    cam = dict(width=224, world_from_camera_blender=[[1,0,0,.2],[0,1,0,0],[0,0,1,.09],[0,0,0,1]])
    return collision_diagnostics(dict(x=0., y=0., yaw=0.), objects, cam, spec, simulator_module(),
        cloud, None if cloud is None else np.full(len(cloud), 2), candidates(spec, state))


def test_one_backbone_and_permutation_equivariant_scorer(motion_spec):
    torch.manual_seed(91)
    model = SharedModel(motion_spec).eval()
    before = state_hash(model.state_dict())
    calls = []
    h = model.backbone.register_forward_hook(lambda *args: calls.append(1))
    x = torch.randn(1,3,224,224)
    a = torch.from_numpy(candidates(motion_spec, [0.,0.])[None])
    with torch.inference_mode():
        out = model(x, a)
        assert len(calls) == 1
        perm = torch.arange(15,-1,-1)
        other = model(x, a[:,perm])
    h.remove()
    assert [tuple(v.shape) for v in out] == list(output_shapes(motion_spec))
    torch.testing.assert_close(other[0], out[0][:,perm])
    for i in range(1,4):
        torch.testing.assert_close(other[i], out[i], atol=0, rtol=0)
    assert torch.max(abs(out[0][:,0] - out[0][:,-1])) > 1e-5
    assert before == state_hash(model.state_dict())
    with pytest.raises(ValueError, match="explicit motion"):
        model(x)


def test_nominal_trace_matches_simulated_track_response(motion_spec):
    sys.path.insert(0, str(ROOT.parent / "virtual_track"))
    from drive_model import integrate, velocity_commands
    from jetank_ml.common import read_json
    drive = read_json(ROOT.parent / "virtual_track/config.json")["drive"]
    b = drive["effective_track_separation_m"]
    state = [.08, .4]
    values = candidates(motion_spec, state)[-1]
    trace = Trace(values, motion_spec)
    vl, vr = state[0]-b*state[1]/2, state[0]+b*state[1]/2
    left, right = velocity_commands(float(values[0]), float(values[1]), drive)
    actual, _ = integrate(dict(x=0.,y=0.,yaw=0.), (vl,vr), left,right,float(values[2]),drive)
    np.testing.assert_allclose(trace.at(1), [actual[k] for k in ("x","y","yaw")], atol=1e-8)
    assert trace.at(1)[0] > 0  # A pivot command still coasts while already moving.


def test_physical_corridor_and_visible_cause(motion_spec):
    objects = [dict(shape="box",x=.2,y=sign*(.202/2+.04),yaw=0.,length=.8,width=.08,height=.2)
               for sign in (1,-1)]
    result = diagnose(motion_spec, objects)
    assert result["candidates"][3]["physical_sweep"]["status"] == "clear"
    obstacle = dict(shape="box", x=.27, y=0., length=.06, width=.1, height=.2)
    hidden = diagnose(motion_spec, [obstacle])["candidates"][9]
    assert hidden["physical_sweep"]["status"] == "blocked"
    assert collision_label(True, 0., hidden["visible_cause_pixels"], motion_spec) is None
    cloud = np.array([[.24, y, .1] for y in (-.02,0.,.02)])
    seen = diagnose(motion_spec, [obstacle], cloud=cloud)["candidates"][9]
    assert collision_label(True, 0., seen["visible_cause_pixels"], motion_spec) == 1


def test_pivot_checks_swept_corners(motion_spec):
    obstacle = dict(shape="cylinder",x=.155,y=.0,radius=.006,height=.2)
    g = diagnose(motion_spec, [obstacle])
    assert not simulator_module().collides(dict(x=0.,y=0.,yaw=0.), [obstacle], motion_spec["robot"], 0.)
    assert g["candidates"][-1]["physical_sweep"]["status"] == "blocked"


def test_motion_validation_fails_closed(motion_spec):
    x = candidates(motion_spec,[0.,0.])[None]
    for column, value in ((0,float("nan")),(2,-1),(4,100)):
        bad=x.copy();bad[0,0,column]=value
        with pytest.raises(ValueError): validate(bad,motion_spec)
    bad=copy.deepcopy(motion_spec);bad["motion"]["candidates"][0]["seconds"]=0
    with pytest.raises(ValueError): validate_contract(bad)


def predictions(spec, u=112., clear=None):
    c = np.tile([-9.,9.,-9.], (1,len(spec["motion"]["candidates"]),1))
    for i in (range(c.shape[1]) if clear is None else clear):
        c[0,i] = [9.,-9.,-9.]
    return (c, np.array([[[u,y] for y in spec["waypoint_rows_px"]]]),
            np.full((1,3),9.), np.full((1,1),9.))


def test_controller_scores_exact_commands_and_pivots(motion_spec):
    from jetank_ml.controller import select_candidate, choose
    a = candidates(motion_spec,[0.,0.])
    selected = select_candidate(predictions(motion_spec),motion_spec,a,max_speed=.12)
    assert selected["candidate_index"] == 3
    np.testing.assert_array_equal(selected["motion"], a[3])
    pivot = select_candidate(predictions(motion_spec, 40., clear=[15]),motion_spec,a)
    assert pivot["speed_mps"] == 0 and pivot["yaw_rate_rps"] > 0
    assert pivot["curvature_per_m"] is None and pivot["execute_s"] == .1
    # Opposite pivot is not a route-following command; lost road isn't guessed.
    assert select_candidate(predictions(motion_spec,40.,clear=[12]),motion_spec,a)["action"] == "stop"
    out = list(predictions(motion_spec));out[3][:] = -9
    assert select_candidate(out,motion_spec,a)["action"] == "stop"
    assert select_candidate(predictions(motion_spec),motion_spec)["action"] == "stop"
    assert choose(predictions(motion_spec),motion_spec,{},.01,motions=a)["action"] == "stop"
    assert choose(predictions(motion_spec),motion_spec,{},1.,motions=a)["reason"] == "stale_frame"


def test_simulation_executes_selected_velocity_without_rescaling(motion_spec):
    sys.path.insert(0,str(ROOT.parent/"virtual_track"))
    from sim_core import choose_sim
    from jetank_ml.controller import MotionSupervisor
    from drive_model import motor_target
    from jetank_ml.common import read_json
    drive=read_json(ROOT.parent/"virtual_track/config.json")["drive"]
    a=candidates(motion_spec,[0.,0.])
    result=choose_sim(predictions(motion_spec,40.,clear=[15]),motion_spec,drive,.12,a,MotionSupervisor(motion_spec))
    vl=motor_target(result["left_pwm"],drive["left_gain"],drive)
    vr=motor_target(result["right_pwm"],drive["right_gain"],drive)
    assert vl < 0 < vr
    assert (vr-vl)/drive["effective_track_separation_m"] == pytest.approx(a[15,1])
    assert choose_sim(predictions(motion_spec,clear=[9]),motion_spec,drive,.12,a,MotionSupervisor(motion_spec))["action"] == "stop"
    slow=dict(drive,max_track_speed_m_s=.01)
    assert choose_sim(predictions(motion_spec),motion_spec,slow,.12,a,MotionSupervisor(motion_spec))["action"] == "stop"


def test_onnx_motion_parity_and_worker_protocol(tmp_path, motion_spec):
    from jetank_ml.model import save_checkpoint
    from jetank_ml.artifacts import export_onnx
    sys.path.insert(0,str(ROOT.parent/"virtual_track"))
    from inference_worker import Predictor
    from model_bridge import ModelBridge
    model=SharedModel(motion_spec).eval()
    checkpoint=tmp_path/"fixture.pt"
    save_checkpoint(checkpoint,model,motion_spec,"merged",initialization="random_TEST_ONLY",
                    trained_tasks=[],deployment_ready=False,smoke_limited=True,diagnostic_fixture=True)
    path=tmp_path/"fixture.onnx"
    assert export_onnx(checkpoint,path,motion_spec)["passed"]
    predictor=Predictor(path)
    rgb=np.zeros((224,224,3),np.uint8)
    with pytest.raises(ValueError): predictor.predict(rgb)
    outputs,_=predictor.predict(rgb,[.08,.6])
    assert outputs[0].shape==(1,16,3)
    bridge=ModelBridge(path,python=sys.executable)
    try:
        ready=bridge.wait()
        assert ready["metadata"]["trained_tasks"]==[]
        with pytest.raises(ValueError): bridge.submit(rgb)
        with pytest.raises(ValueError): bridge.submit(rgb,[float("nan"),0.])
        assert bridge.pending is None
        bridge.submit(rgb,[.08,.6])
        prediction=bridge.wait()
        np.testing.assert_allclose(prediction["motions"],candidates(motion_spec,[.08,.6]))
        np.testing.assert_allclose(prediction["outputs"][0],outputs[0],atol=1e-6)
    finally:
        bridge.close()


def test_prepared_motion_labels_preserve_images_splits_and_road():
    from jetank_ml.common import read_jsonl
    from jetank_ml.data import validate as validate_data
    from jetank_ml.learning import FrameDataset
    path=ROOT/"runs/action_v6_20261116/prepared_bounded/dataset.jsonl"
    if not path.exists(): pytest.skip("Local generated label fixture not installed")
    spec=contract(ROOT/"configs/contract_motion_v6.json")
    assert validate_data(path,spec)["rows"]==120
    rows=read_jsonl(path)
    old=read_jsonl(ROOT/"runs/auto_labels_20261116_01/prepared_visible_v5_physical/dataset.jsonl")
    by_hash={r["image_sha256"]:r for r in old}
    seen={}
    for r in rows:
        previous=by_hash[r["image_sha256"]]
        for key in ("waypoints_px","waypoint_valid","waypoint_visible","road_visible"):
            assert previous["labels"][key]==r["labels"][key]
        assert seen.setdefault(r["image_sha256"],r["split"])==r["split"]
        assert len(r["motions"])==len(r["labels"]["collision"])==16
        for label,evidence in zip(r["labels"]["collision"],r["annotation_audit"]["collision_geometry"]["candidates"]):
            if label==1: assert evidence["visible_cause_pixels"]>=3
    dataset=FrameDataset(path,spec,"train")
    _,target,_=dataset[0]
    assert target["motions"].shape==(16,5)
    assert "annotation_audit" not in target


@pytest.mark.parametrize("omega", [.4,.8])
def test_clear_pivot_never_spins_indefinitely(motion_spec, omega):
    from jetank_ml.controller import MotionSupervisor
    guard=MotionSupervisor(motion_spec)
    pivot=dict(action="pivot",speed_mps=0.,yaw_rate_rps=omega,execute_s=.1)
    count=0
    for _ in range(100):
        command=guard.filter(pivot)
        if command["action"]=="stop": break
        guard.observe(command,0.,omega,.1)
        count+=1
    assert 0 < count <= 20
    assert command["reason"] in ("pivot_time_budget_exhausted","pivot_angle_budget_exhausted")
    assert guard.filter(pivot)["action"]=="stop"


def test_left_right_oscillation_and_tiny_forward_do_not_reset_budget(motion_spec):
    from jetank_ml.controller import MotionSupervisor, stop
    guard=MotionSupervisor(motion_spec)
    left=dict(action="pivot_left",speed_mps=0.,yaw_rate_rps=.8,execute_s=.1)
    right=dict(left,action="pivot_right",yaw_rate_rps=-.8)
    guard.observe(guard.filter(left),0.,.8,.1)
    assert guard.filter(right)["reason"]=="pivot_direction_reversal_without_progress"
    guard.observe(stop("wait"),0.,0.,10.)
    assert guard.filter(left)["action"]=="stop"
    forward=dict(action="forward",speed_mps=.08,yaw_rate_rps=0.,execute_s=.1)
    guard.observe(forward,0.,0.,10.)  # Commanding forward without motion is not progress.
    assert guard.filter(left)["action"]=="stop"
    guard.observe(forward,.08,0.,.1)
    assert guard.filter(left)["action"]=="stop"  # 8mm is insufficient.
    guard.observe(forward,.08,0.,2.)
    assert guard.filter(left)["action"]!="stop"


def test_simulated_pivot_budget_includes_braking(motion_spec):
    sys.path.insert(0,str(ROOT.parent/"virtual_track"))
    from sim_core import Episode, choose_sim
    from geometry import load_config
    config=load_config()
    frame={"pose":dict(x=0.,y=0.,yaw=0.), "layout":{
        "points":[[0.,0.],[2.,0.],[2.,2.],[0.,2.]], "route_id":"outer"}, "scenario":"on_track"}
    episode=Episode(frame,config,[],seconds=4.,motion_spec=motion_spec)
    commands=[]
    while not episode.termination:
        a=candidates(motion_spec,episode.inference_state(motion_spec))
        selected=choose_sim(predictions(motion_spec,40.,clear=[15]),motion_spec,
                            config["drive"],.12,a,episode.motion_supervisor)
        commands.append(episode.advance(selected)["command"])
    assert any(c["reason"]=="pivot_angle_budget_exhausted" for c in commands)
    assert all(c["action"]=="stop" for c in commands[-10:])
    assert 0 < episode.pose["yaw"] <= motion_spec["motion"]["supervision"]["max_pivot_angle_rad"]
    assert max(abs(v) for v in episode.velocities) < 1e-6
    assert episode.distance == pytest.approx(0.)
