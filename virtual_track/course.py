"""Open collision test courses. Geometry for rendering, scoring and reports only."""
import math

# label, nominal length along x, default time budget
MODES = {
    "full": ("종합 · 출발부터 결승까지", 3.84, 65),
    "straight": ("직선 · 장애물 없음", .80, 15),
    "fork_left": ("갈림길 · 왼쪽 열림", 1.68, 30),
    "fork_right": ("갈림길 · 오른쪽 열림", 1.68, 30),
    "gap": ("통로 · 양쪽 장애물", .94, 18),
    "narrow": ("정지 · 18cm 통로", .94, 18),
    "wall": ("정지 · 전면 차단", .94, 18),
}
COLORS = {
    "주황": (.90, .115, .012), "청색": (.018, .105, .76),
    "회색": (.24, .24, .24), "흰색": (.84, .83, .78),
    "검정": (.023, .024, .028),
}
SHAPES = {"box": "상자", "cylinder": "원기둥", "sphere": "공", "board": "차단판"}
GAPS = (30, 26, 36)
SIDES = {1: "왼쪽", -1: "오른쪽"}


def solid(name, x, y, shape, color):
    length, width, height = {"box": (.115,.126,.105), "sphere": (.12,.12,.12),
                             "cylinder": (.108,.108,.16), "board": (.035,.19,.135)}[shape]
    return dict(name=name, x=x, y=y, shape=shape, color=COLORS[color], tone=color,
                yaw=0., length=length, width=width, height=height, radius=width/2, collidable=True)


def gate(x, gap, shape, color, name):
    pair = []
    for i, side in enumerate((1, -1)):
        obj = solid(name+str(i), x, 0., shape[i], color[i])
        obj["y"] = side*(gap/100 + obj["width"])/2
        pair.append(obj)
    return pair


def fork_offset(x):
    # 44 cm for each turn, with a level section through the obstacle.
    t = max(0., min(1., min(x, 1.08-x)/.44))
    return .078*(1-math.cos(math.pi*t))


def layout_for(mode, seed, gap=30, first=0):
    if gap not in GAPS or first not in (-1,0,1) or mode not in MODES:
        raise ValueError("잘못된 충돌 검증 코스 설정")
    start = -MODES[mode][1]/2
    finish = -start
    course = dict(mode=mode, start=start, finish=finish, stages=[], paths=[], forks=[], stop_x=None)
    objects = []
    sides = first or (1 if seed % 2 == 0 else -1)
    shapes = [list(SHAPES)[(seed+i)%len(SHAPES)] for i in range(6)]
    colors = [list(COLORS)[(seed//2+i)%len(COLORS)] for i in range(6)]

    def stage(title, x, kind, **details):
        course["stages"].append(dict(title=title, x=x, kind=kind, **details))

    def passage(x, i, width):
        pair = gate(x, width, shapes[i:i+2], colors[i:i+2], f"Gate_{i}_")
        objects.extend(pair)
        stage(f"{width}cm 통로", x, "gap", width_cm=width,
              objects=[o["name"] for o in pair])

    def fork(x, side, i):
        course["forks"].append(x)
        blocker = solid(f"Block_{i}", x+.46, -side*.156, shapes[i], colors[i])
        objects.append(blocker)
        stage(f"갈림길 · {SIDES[side]} 열림", x+.46, "fork", side=side, objects=[blocker["name"]])
        stage("본선 복귀", x+1.10, "merge")

    if mode == "full":
        stage("직선", start+.24, "straight")
        passage(start+.47, 0, gap)
        fork(start+.80, sides, 2)
        passage(start+2.19, 3, gap)
        fork(start+2.50, -sides, 5)
    elif mode.startswith("fork_"):
        fork(start+.30, 1 if mode=="fork_left" else -1, 2)
    elif mode == "gap":
        passage(start+.47, 0, gap)
    elif mode in ("wall","narrow"):
        x = start+.55
        if mode == "wall":
            wall = solid("Wall", x, 0., "board", colors[0])
            wall["width"] = .64
            objects.append(wall)
        else:
            objects.extend(gate(x, 18, ["box"]*2, colors[:2], "Narrow_"))
        course["stop_x"] = min(o["x"]-o["length"]/2 for o in objects)
        stage("차단 앞 정지" if mode=="wall" else "18cm 앞 정지", x, "stop",
              objects=[o["name"] for o in objects])
    else:
        stage("직선", start+.40, "straight")

    if course["stop_x"] is None:
        stage("결승", finish, "goal")
    # The tape extends past the finish so the forward camera can see it until crossing.
    last = start-.24
    for x in course["forks"]:
        course["paths"].append([(last,0.),(x,0.)])
        for sign in (1,-1):
            course["paths"].append([(x+i*.01,sign*fork_offset(i*.01)) for i in range(109)])
        last = x+1.08
    course["paths"].append([(last,0.),(finish+.55,0.)])
    return course, objects


def make_frame(layout, mode, seed, gap=30, first=0):
    course, objects = layout_for(mode, seed, gap, first)
    # The two endpoints are the longitudinal distance axis, never a closed road.
    axis = [(course["start"],0.),(course["finish"],0.)]
    return dict(seed=seed, scenario="on_track", course=course, objects=objects,
                layout=dict(layout, points=axis, reference_map=None, route_id="collision_course"),
                pose=dict(x=course["start"], y=0., yaw=0.))


def draw_surface(frame, cube, material, track_mesh, tape):
    course = frame["course"]
    mat = material("Validation mat",frame["layout"]["floor_color"],noise=True)
    cube("Test_mat",(.12,0,-.004),(course["finish"]-course["start"]+1.6,1.62,.01),mat)
    for i,path in enumerate(course["paths"]):
        track_mesh(path,frame["layout"]["line_width"],tape,False,f"Lane_{i}")
    for name,key,color in (("Start","start",(.04,.45,.33)), ("Finish","finish",(.13,.36,.80))):
        if key=="finish" and course["stop_x"] is not None:
            continue
        paint = material(name,color)
        for sign in (-1,1):
            cube(name,(course[key],.125*sign,.0015),(.025,.16,.001),paint,3)
