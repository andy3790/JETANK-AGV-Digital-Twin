"""Run the real notebook in a temporary copy of a built kit, without opening a browser."""
import argparse
import asyncio
from pathlib import Path
import os
import sys
from unittest.mock import patch
import nbformat
from nbclient import NotebookClient

def verify(root, simulate):
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    sys.path.insert(0,str(root/"support"))
    import start
    with patch.object(start.subprocess,"call",return_value=0) as launch:
        start.start(sys.executable,dict(os.environ))
        os.environ.update(launch.call_args.kwargs["env"])
    book = nbformat.read(root/"Collision_Lab.ipynb", as_version=4)
    nbformat.validate(book)
    check = """
app = 실습실
import lab
from jetank_ml import team
assert app.model.value is None
assert len(app.tabs.children)==4
assert app.backend.value=='AUTO' and app.follow.value=='rejoin' and app.avoidance.value=='avoid'
assert app.map_mode.value=="mat"
app.map_mode.value="course"
assert app.duration.value==65 and app.course_mode.value=="full"
left = bytes(app.course_preview.value)
assert b"<svg" in left and app.probes.value
app.first_open.value=-1
assert left!=bytes(app.course_preview.value)
app.course_mode.value="gap"
assert app.duration.value==18 and app.first_open.layout.display=="none"
app.map_mode.value="mat"
assert app.duration.value==12
assert app.placement.value=='block'
app.placement.value='required'
app.avoidance.value='road_only'
app.placement.value='block'
assert app.avoidance.value=='avoid' and 'road_only' not in app.avoidance.options.values()
app.scenario.value='lost'
assert app.placement.value=='required'
app.scenario.value='on_track'
assert app.placement.value=='block'
assert app.selected()==[lab.DATA/"02_standard/dataset.jsonl"]
app.data.children[0].value=True
app.data.children[1].value=False
app.epochs.value=1
app.title.value='테스트'
app.device.value='cpu'
def click(i):
    app.buttons[i].click()
    assert app.progress.bar_style=='success',app.message.value
    print(app.message.value)
click(0)
assert '검증 미탐' in app.train_output.value
first=app.current()
assert first.name=='balanced.pt'
click(1)
assert lab.read_json(app.report_path)['split']=='val'
app.split.value='test'
click(1)
assert lab.read_json(app.report_path)['split']=='test'
click(2)
ckpt, meta = team._read_delivery(app.folder/'collision_head.zip','collision',lab.SPEC,lab.read_json(team.REFERENCE))
model,rec,_,_ = team._head(first)
assert meta['source_checkpoint_sha256']==lab.file_hash(first)
assert all(lab.torch.equal(t,model.collision_head.state_dict()[k]) for k,t in ckpt.items())
photo=next((lab.DATA/'01_starter/images').glob('*'))
assert len(lab.photo(first,photo.read_bytes(),0.,0.))==16
app.resume.value=first
click(0)
assert first!=app.current()
assert first.exists()
assert lab.read_json(app.current().parent/'run.json')['resume_head']==str(first)
for s in app.scenes.values():s.value=False
app.buttons[4].click()
assert app.progress.bar_style=='danger'
print('NOTEBOOK_OK')
"""
    if simulate:
        check += """
app.scenes['obstacle'].value=True
app.scenes['on_track'].value=True
app.groups.value=3
app.gseed.value=276130
click(4)
assert any(len(lab.read_jsonl(p))==30 for p in app.selected())
assert "최근 렌더링" in app.render_info.value
app.duration.value=1
app.episodes.value=2
click(5)
assert (app.folder/'index.html').exists()
summary = lab.read_json(app.folder/"summary.json")
assert summary['model']['steering']=='12_rejoin_priority'
viewer = app.replay
assert viewer.run.value == app.folder and viewer.episode.value == 0
assert viewer.photo.value.tobytes().startswith(b"\\x89PNG") and b"<svg" in viewer.map.value.tobytes()
viewer.seek.value=viewer.seek.max
assert viewer.photo.value.tobytes()==(viewer.directory/"frames"/f"{viewer.seek.max:06d}.png").read_bytes()
viewer.episode.value=1
assert viewer.seek.value==0 and viewer.directory.name.startswith("episode_001_")
viewer.jumps.children[-1].click()
assert viewer.seek.value==viewer.seek.max
from unittest.mock import patch
with patch("os.startfile", create=True) as opening:
    viewer.open.click()
    opening.assert_called_once_with(str(viewer.directory/"index.html"))
print('REPLAY_OK')
assert '정지 집계' in app.sim_output.value and 'time_limit' in app.sim_output.value
assert 'stalled' in lab.outcomes.guide()
trial=summary['results'][0]['placement']
assert trial['mode']=='block' and trial['visible_pixels']>=100
assert '예상 접촉' in app.sim_output.value
assert summary['cycles']['backend'] in ('OPTIX','CUDA','CPU')
print('SIM_OK',summary['cycles'])
app.map_mode.value='course'
app.gap.value=26
app.episodes.value=1
app.duration.value=1
click(5)
report = lab.read_json(app.folder/'summary.json')
assert report['results'][0]['course']=='gap'
assert report['results'][0]['stages'][1]['status']=='pending'
assert len(report['probes']['rows'])==43 and report['probes']['pairs']==20
assert report['probes']['rows'][1]['hit']==False and report['probes']['rows'][2]['hit']==True
assert app.replay.run.value==app.folder and '26cm' in app.replay.gates.value
assert '헤드 단독 검사' in app.sim_output.value and 'data:image/jpeg' in app.sim_output.value
assert '결승' in (app.replay.directory/'index.html').read_text(encoding='utf8')
assert 'probes/42.png' in (app.folder/'index.html').read_text(encoding='utf8')
app.replay.jumps.children[-1].click()
assert app.replay.seek.value==9
app.replay.run.index=1
assert not app.replay.gates.value
app.replay.run.index=0
assert '26cm' in app.replay.gates.value
print('COURSE_OK')
"""
    book.cells.append(nbformat.v4.new_code_cell(check))
    NotebookClient(book,timeout=900,kernel_name="jetank-lab").execute(cwd=str(root))
    assert any("application/vnd.jupyter.widget-view+json" in o.get("data",{}) for o in book.cells[1].outputs)
    for result in book.cells[-1].outputs:
        if result.output_type=='stream':
            print(result.text)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--simulate",action="store_true")
    args=parser.parse_args()
    verify(args.folder.resolve(),args.simulate)
