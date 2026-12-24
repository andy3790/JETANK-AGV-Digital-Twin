"""PC: compile observations from completed field runs. Never ingest simulated poses."""
import argparse
import json
from pathlib import Path

from ..navigation import BlockEvent, Fix, Passage, RoadGraph, Run, TURNS, Visit
from ..navigation.graph import Rejected
from ..phase11.lap_gates import Lap
from ..phase11.route_audit import load
from .course import inside
from .field_audit import audit
from .mat import AREAS, DOTS, ROADS

ENV, VERSION = 'jetank-mat', 'ccw-17'
STOPS = {'home', 'blue', 'inner'}
GATES = {2:'orange', 3:'green', 5:'purple', 6:'blue', 7:'red'}
ARMS = {'green': ('LEFT','inner'), 'red': ('RIGHT','outer')}


def build(root):
    graph = RoadGraph(ENV, VERSION, 'observed')
    first, rejected = {}, []
    for tag in ('route03','route04','route05','qt02','qt04'):
        lap = tag.startswith('route')
        folder = root/('11' if lap else '12')
        if lap:
            result = load(folder, tag)
            if not (result['reason'] == 'finish' and result['lap']['zero_returned']
                    and inside('home', result['lap']['final_xy'])):
                raise ValueError('unconfirmed finish')
            goal = 'home'
        else:
            evidence = audit(folder, tag)
            if not (evidence['arrived'] and evidence['inside']):
                raise ValueError('unconfirmed stop')
            result, goal = evidence['route'], evidence['goal']
        run = Run(ENV, VERSION, tag, 'record-'+tag)
        graph.begin(run)
        entries, gates, previous = [], Lap(), 0
        rows = [json.loads(line) for line in (folder/(tag+'.jsonl')).read_text().splitlines()]
        for index, row in enumerate(rows):
            stamp, point = (row[0],row[1]) if lap else (row[0],row[2])
            if lap and row[2] == 'post':
                break
            gates.observe(stamp, point)
            if gates.origin and not entries:
                entries.append(('start', index, stamp))
            count = len(gates.history)
            if count == previous:
                continue
            previous = count
            if count in GATES and GATES[count] != goal:
                entries.append((GATES[count], index, stamp))
            if count in (4,8):
                junction = 'green' if count == 4 else 'red'
                turn, branch = ARMS[junction]
                # Only split a traversal where a corridor sample proves the turn.
                if result[junction]['matched'] and result['plan'][junction] == turn and goal != branch:
                    pts = [(i,r) for i,r in enumerate(rows[index:],index)
                           if r[1] and inside(branch,r[1])]
                    if not pts:
                        raise ValueError('missing branch sample')
                    i, r = pts[0]
                    entries.append((branch,i,r[0]))
                elif not result[junction]['matched'] and goal != branch:
                    rejected.append([tag, junction])
        if not entries or entries[0][0] != 'start' or previous != {'home':9,'inner':4,'blue':6}[goal]:
            raise ValueError('incomplete gates')
        entries.append((goal,len(rows)-1,rows[-1][0]))
        prev = None
        for node, frame, stamp in entries:
            vid = tag+'-'+str(frame)
            stop = node in STOPS
            area = 'green' if node == 'inner' else node
            visit = Visit(visit_id=vid, node_id=node, match_ref=vid+'-gate',
                          revisit_of=first.get(node), frame_id=frame, capture_ms=round(1000*stamp),
                          kind='stop' if stop else 'junction' if node in ARMS else 'marker',
                          color=node if node in AREAS else None, confidence=1.,
                          area_id=area if stop else None, stop_id=node if stop else None)
            first.setdefault(node, vid)
            via = None
            if prev:
                src, prior = prev
                key = src+'-'+node
                if key not in ROADS:
                    raise ValueError(key)
                turn = result['plan'].get(src) if src in ARMS else None
                branch_ok = not turn or result[src]['matched']
                # qt02 terminates inside the fork before a third transit sample.
                # Require six stationary in-box observations AND continuous arm evidence.
                if node == goal == 'inner':
                    branch_ok = (turn == 'LEFT' and result[src]['continuous_near']
                                 and all(inside(node,r[2]) for r in rows[-6:]))
                if branch_ok:
                    via = Passage(segment_id=key, from_visit=prior, direction='forward',
                                  entry='ccw', exit='ccw', traversal_ref=prior+'..'+vid,
                                  confidence=1., turn=turn, branch_ref=tag+'/'+src if turn else None,
                                  arrival_ref=tag+'/rest' if node == goal else None)
            graph.observe(run, visit, via)
            prev = node, vid
        graph.end(run)
    view = graph.snapshot()
    segments = {s['segment_id']: [e['run_id'] for e in s['evidence'] if e['verified']]
                for s in view['segments'] if s['available']}
    stops = {s['end']:e['run_id'] for s in view['segments'] for e in s['evidence']
             if e['verified'] and e['arrival_ref']}
    index = dict(source=view['source'], version=VERSION, segments=segments, stops=stops,
                 dropped=rejected, areas={key:dict(bounds=b, stops=[k for k in stops if
                     (k == key or (key == 'green' and k == 'inner'))]) for key,b in AREAS.items()},
                 targets={k:dict(xy=v, verified=k in stops) for k,v in DOTS.items()})
    return graph, index


def detour(graph):
    """Isolated scenario. The graph is a private copy loaded for this check only."""
    run = Run(ENV, VERSION, 'blocked-test', 'offline')
    graph.begin(run)
    fix = Fix(run=run,node_id='start',direction='forward',approach='ccw',
              frame_id=1,capture_ms=100,confirmed=True)
    def path():
        preview = graph.preview(run,fix,'blue',agv_now_ms=101,supported_turns=TURNS)
        return [s['segment_id'] for s in preview['segments']]
    direct = path()
    graph.block(BlockEvent(run,'green-purple',1,True))
    changed = path()
    graph.block(BlockEvent(run,'green-inner',2,True))
    try:
        path()
    except Rejected as exc:
        if str(exc) != 'UNREACHABLE':
            raise
    else:
        raise ValueError('double block ignored')
    if 'green-purple' not in direct or 'green-inner' not in changed or 'green-purple' in changed:
        raise ValueError('unexpected route')
    return dict(before=direct,after=changed,both='UNREACHABLE',physical_bypass='not_tested')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    g, manifest = build(args.root)
    args.out.mkdir(exist_ok=True, parents=True)
    g.save(args.out/'journal.json')
    for name,obj in [('observed',manifest),('graph',g.snapshot()),('reroute',detour(g))]:
        (args.out/(name+'.json')).write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
    print(manifest['segments'], manifest['stops'])
