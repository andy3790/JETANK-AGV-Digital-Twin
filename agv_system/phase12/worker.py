"""One-shot Phase 12 worker. Apply the selected R12 speed and motor leases."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
import errno
import io
import json
import math
import os
import select
import signal
import socket
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"phase11"))
sys.path.insert(0, str(ROOT/"agv_system/phase11"))
sys.path.insert(0, str(ROOT/"agv_system/phase12"))
from approach import FrontTrip, Output
from lap_window import LapWindow, inner_reverse_limit, supervisor, valid_cruise
from tracking import Balance, GreenCenter, sample, trial_options
if __package__:
    from .turn import FIELD_YAW_GAIN, PWM, Turn, observe, checked_turn
else:
    from turn import FIELD_YAW_GAIN, PWM, Turn, observe, checked_turn

MAX_AGE, LEASE = .20, .18


@contextmanager
def motor_lock(engine):
    """Exclude all upload folders, and interoperate with the previous Road_Head_Lab."""
    import fcntl
    folder = Path(engine).resolve().parent
    with ExitStack() as stack:
        shared = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
        try:
            shared.bind("\0jetank-road-motors-v1")
            for path in set((folder / "road_fp32.engine", folder.parent / "Road_Head_Lab" / "road_fp32.engine")):
                if path.is_file():
                    handle = stack.enter_context(path.open("rb"))
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EADDRINUSE, errno.EWOULDBLOCK, errno.EAGAIN):
                raise RuntimeError("다른 주행 세션이 모터를 사용 중입니다.") from exc
            raise
        yield

def motor_worker(stream, engine_path, max_pwm, robot_factory=None, status=None, report=None,
                 reverse_limit=None, turn_sign=None):
    """A fresh command powers the tracks only until its lease expires."""
    with motor_lock(engine_path):
        if robot_factory is None:
            from jetbot import Robot
            robot_factory = Robot
        robot = robot_factory()
        frame, capture, expires = None, None, None
        try:
            robot.stop()
            print("READY", file=status, flush=True)
            if report:
                report("stop_returned", "startup", None, None, 0., 0., None)
            poller = select.poll()
            poller.register(stream, select.POLLIN)
            while True:
                timeout_ms = None
                if expires is not None:
                    remaining = expires - time.monotonic()
                    if remaining <= 0:
                        robot.stop()
                        if report and frame is not None:
                            report("stop_returned", "lease_expired", frame, capture, 0., 0., expires)
                        expires = None
                        continue
                    timeout_ms = int(math.ceil(remaining * 1000))
                events = poller.poll(timeout_ms)
                if not events:
                    continue
                # A closed control pipe takes priority over queued forward commands.
                if events[0][1] & (select.POLLHUP | select.POLLERR | select.POLLNVAL):
                    break
                line = stream.readline()
                if not line:
                    break
                fields = line.split()
                frame = int(fields.pop()) if len(fields) == 4 else None
                capture, left, right = map(float, fields)
                now = time.monotonic()
                # Only the road package supplies a signed inner-track envelope.
                floor = -reverse_limit(max(left, right)) if reverse_limit is not None else 0.
                if turn_sign is not None:
                    if (turn_sign not in (-1,1) or max_pwm!=PWM or left!=-right or
                            not 0. < turn_sign*left <= PWM):
                        raise ValueError("invalid opposed tracks")
                    floor = -PWM
                if not math.isfinite(capture) or not all(floor <= v <= max_pwm for v in (left, right)):
                    raise ValueError("모터 명령 범위 오류")
                if (left == right == 0) or not 0 <= now - capture < MAX_AGE:
                    action = "already_stopped"
                    if expires is not None:
                        robot.stop()
                        action = "stop_returned"
                        expires = None
                    if report and frame is not None:
                        reason = "zero_command" if left == right == 0 else "stale_capture"
                        report(action, reason, frame, capture, 0., 0., None)
                    continue
                expires = min(capture + MAX_AGE, now + LEASE)
                robot.set_motors(left, right)
                if report and frame is not None:
                    report("set_motors_returned", "fresh_command", frame, capture, left, right, expires)
        finally:
            robot.stop()
            if report:
                report("stop_returned", "worker_exit", frame, capture, 0., 0., expires)


def still(cam, done, last, tx=None, index=0, confirm=None):
    """Verify a stable forward view on distinct frames after output zero."""
    import cv2
    if done.read_text() != "finish":
        return
    first, count, ref = None, 0, None
    deadline = time.monotonic()+2.5
    while time.monotonic() < deadline:
        bgr, ts, pts = cam.read()
        if pts <= last or not 0 <= time.monotonic()-ts < .20:
            return
        last = pts
        if confirm is not None and not confirm(bgr):
            return
        if tx is not None:
            tx.push(index,ts,bgr,None)
            index += 1
        gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (56, 56))
        if gray.std() < 8:
            return
        if ref is None or cv2.absdiff(ref, gray).mean() > 3.:
            first, count, ref = ts, 0, gray
        count += 1
        if count >= 6 and ts-first >= .40:
            tmp = done.with_suffix(".rest.tmp")
            with tmp.open("x") as f:
                f.write("{} {}".format(count, ts-first))
            os.replace(str(tmp),str(done.with_suffix(".rest")))
            return


def camera(folder, done, plan, cruise, trial, config, prepared=None):
    from wire import Sender
    clockwise = config.get("direction") == "cw"
    import cv2
    from agv_system.jetson.vision import Camera
    from agv_system.jetson.runtime import NanoModel
    from agv_system.edge import Frame
    from field_route_choice import attach_route

    cv2.setNumThreads(1)
    # Reuse only immutable weights and the camera. Reset all control history.
    model = prepared[0] if prepared else NanoModel(folder.parent/"jetson9d")
    policy = model.new_policy(seconds=time.monotonic)
    route = attach_route(policy, plan, join=trial in ("purple", "balance"), clockwise=clockwise)
    if config.get("departure","home")!="home":
        start = FrontTrip(config["goal"],cruise,clockwise=clockwise,departure=config["departure"])
        route.depart(start.index,start.past)
    balance = Balance() if trial == "balance" else None
    center = GreenCenter() if not trial and not clockwise else None
    if trial in ("measure", "sample"):
        balance = Balance("orange")
    tx = Sender(config.get("camera_host"),config.get("camera_session"))
    cam = prepared[1] if prepared else Camera()
    last, streak, running = -1, 0, False
    try:
        if prepared:
            # Drop the appsink sample held across the stop and heartbeat barrier.
            _, _, last = cam.read()
        for index in range(1, 3201):
            if done.exists():
                still(cam, done, last, tx, index)
                break
            bgr, ts, pts = cam.read()
            if pts <= last or (prepared and ts <= config["accepted_at"]):
                raise ValueError("PTS")
            last = pts
            frame = Frame("onsite", index, int(ts*1000), bgr, pts, ts)
            lane = policy(frame, cruise, lambda: int(time.monotonic()*1000))
            if route.event:
                print("ARM", index, *route.event, file=sys.stderr)
            if route.fault:
                print("FAULT", route.fault, file=sys.stderr)
            choice = policy._ctl.choice or {}
            if choice.get("left_preview"):
                print("TRIM", index, choice["left_preview"], file=sys.stderr)
            pwm = lane.pwm
            age = time.monotonic()-ts
            good = (not route.fault and lane.path_ok and pwm and
                    min(pwm) >= -inner_reverse_limit(max(pwm)) and
                    0 < max(pwm) <= cruise and 0 <= age < .20)
            streak = streak+1 if good else 0
            color = policy._model._module.marker(bgr)
            observation = policy._ctl.observation or {}
            if center:
                pwm = center.apply(pwm if good else None, ts, route, choice, observation)
            if balance and streak >= 3:
                pwm = balance.apply(pwm, ts, choice.get("bottom_error_px"), color,
                                    observation.get("bottom_source") == "single",
                                    lane.cause == "tracking" and not route.event and
                                    balance.permitted(lane.rejoin, choice) and age < .12)
                if balance.first is not None and not balance.closed:
                    print("EQUAL", index, file=sys.stderr)
            tx.push(index, ts, bgr, pwm if good and streak >= 3 else None)
            print("STEER", sample(index, choice, observation, lane.pwm, pwm), file=sys.stderr)
            print("PREVIEW", index, lane.cause, pwm, round(age*1000, 1), streak, file=sys.stderr)
            print("CONTEXT", index, color, lane.rejoin,
                  choice.get("inner_reverse_phase"), file=sys.stderr)
            if (running and not good) or (not running and index > 20):
                break
            if streak >= 3:
                arm = route.event[0] if route.event and (route.event[4] >= 198 or (
                    clockwise and route.event[0] in route.used)) else "-"
                label = "RESUME "+plan["run"] if prepared and not running else "ROAD"
                print(label, ts, pwm[0], pwm[1], index, color or "-", arm, flush=True)
                running = True
    finally:
        tx.active = False
        if not prepared:
            cam.close()


def run(folder, tag, goal, cruise, mock=False, join=False, entry=False, clockwise=False, pivot=None,
        departure="home", wrap=False, redirect_limit=None, resume_at=None, factory=None):
    turn = Turn(pivot) if pivot is not None else None
    trip = None if turn else FrontTrip(goal, cruise, join, entry, clockwise,departure,wrap)
    target = folder/(tag+".target") if redirect_limit is not None else None
    done = folder/(tag+".done")
    watch = folder/(tag+".watch")
    terminal, events, profiles = [], [], []
    ready, finished = threading.Event(), threading.Event()
    window, governor = turn or LapWindow(cruise), Output(cruise)
    reason = "no_ready"
    started = time.monotonic()

    def health():
        try:
            payload = watch.read_text()
            now = time.monotonic()
            verdict = supervisor(payload, now)
            if verdict != "seen":
                if not terminal:
                    terminal.extend([verdict, now, payload])
                return verdict
            return "seen"
        except (OSError, ValueError):
            return "no_monitor"

    if health() != "seen" or done.exists():
        raise SystemExit("no live supervisor")

    class Fake:
        def stop(self):
            pass

        def set_motors(self, left, right):
            pass

    def stop(*_):
        raise SystemExit("stop")

    def report(action, why, index, capture, left, right, deadline):
        events.append((action, why, index, round(capture, 5) if capture else None,
                       round(time.monotonic(), 5), left, right,
                       round(deadline, 5) if deadline else None))
        if why == "startup":
            ready.set()
        if why in ("lease_expired", "stale_capture"):
            finished.set()

    def issue():
        nonlocal reason, target
        try:
            if not ready.wait(5):
                return
            pending = resume_at is not None
            while not finished.is_set():
                now = time.monotonic()
                limit = window.deadline if window.count else started+(2. if pending else 20.)
                reason = "end_time" if not turn and window.count and limit == window.start+85. else "input_timeout"
                if now >= limit or not select.select([sys.stdin], [], [], limit-now)[0]:
                    return
                data = sys.stdin.readline(160).split()
                if pending:
                    # An unread final pivot measurement can still be in the pipe.
                    # Only the first tagged, newly captured road sample can arm it.
                    reason = "handoff"
                    if len(data)==4 and data[0]=="PIVOT" and float(data[1])<resume_at:
                        continue
                    if (len(data)!=8 or data[:2]!=["RESUME",tag]
                            or not float(data[2])>resume_at):
                        return
                    data = ["ROAD"]+data[2:]
                    pending = False
                if turn:
                    reason = "turn_lost"
                    if len(data)!=4 or data[0]!="PIVOT":
                        return
                    reason = health()
                    if reason!="seen" or finished.is_set():
                        return
                    ts, angle, index = float(data[1]), float(data[2]), int(data[3])
                    pair = turn.update(index,ts,angle,time.monotonic())
                    if pair is None:
                        reason = turn.reason
                        return
                    if index%3==0:
                        path = folder/(tag+".local")
                        tmp = path.with_suffix(".local.tmp")
                        tmp.write_text("{} {} {}".format(round(turn.angle), max(pair), int(turn.braking)))
                        os.replace(str(tmp),str(path))
                    os.write(wr, ("{} {} {} {}\n".format(ts, pair[0], pair[1], index)).encode("ascii"))
                    continue
                reason = "no_path_or_end"
                if len(data) != 7 or data[0] != "ROAD":
                    return
                ts, left, right = map(float, data[1:4])
                index = int(data[4])
                reason = health()
                if reason != "seen":
                    return
                reason = "gate"
                now = time.monotonic()
                if now >= limit or finished.is_set() or not window.accept(index, ts, left, right, now):
                    return
                reason = trip.observe(ts, data[5], data[6])
                if reason != "seen":
                    terminal.extend([reason, time.monotonic(), "{} {}".format(ts, reason)])
                    return
                reason = "gate"
                if target and target.exists():
                    stamp,key = target.read_text().split()
                    result = trip.redirect(key,redirect_limit) if 0<=now-float(stamp)<1.25 else None
                    ack = folder/(tag+".choice")
                    tmp = ack.with_suffix(".choice.tmp")
                    tmp.write_text(" ".join((key,)+(result or ("late","-"))))
                    os.replace(str(tmp),str(ack))
                    target = None
                pair = governor.apply(left, right, trip.limit)
                trip.applied(pair)
                if not (0 < max(pair) <= cruise and min(pair) >= -inner_reverse_limit(max(pair))):
                    return
                profiles.append((index, trip.limit, data[5], data[6], ts))
                if index % 5 == 0:
                    path = folder/(tag+".local")
                    tmp = path.with_suffix(".local.tmp")
                    tmp.write_text("{} {} {} {} {} {}".format(
                        trip.index, max(pair), int(trip.braking), ts, trip.s, trip.s-trip.origin))
                    os.replace(str(tmp), str(path))
                os.write(wr, ("{} {} {} {}\n".format(ts, pair[0], pair[1], index)).encode("ascii"))
            reason = "lease"
        finally:
            os.close(wr)

    signal.signal(signal.SIGTERM, stop)
    rd, wr = os.pipe()
    thread = threading.Thread(target=issue, daemon=True)
    thread.start()
    try:
        with os.fdopen(rd, "rb", buffering=0) as stream:
            motor_worker(stream, ROOT/"jetson9d/road.engine", cruise,
                         robot_factory=Fake if mock else factory, status=io.StringIO(),
                         report=report, reverse_limit=inner_reverse_limit,
                         turn_sign=turn.sign if turn else None)
    finally:
        tmp = done.with_suffix(".done.tmp")
        tmp.write_text(reason)
        os.replace(str(tmp), str(done))
        print("END", reason, "COUNT", window.count, "LAST", events[-2:], flush=True)
        print("TERMINAL", reason, terminal, file=sys.stderr, flush=True)
        print("PROFILE", profiles, file=sys.stderr, flush=True)
        print("TRACE", events, file=sys.stderr, flush=True)
    if not events or events[-1][1] != "worker_exit":
        raise RuntimeError("no final stop")
    return reason


def continuation(folder, tag, cruise):
    """One transition only. Workers cannot choose the next trip themselves."""
    from field_plan import load_plan, unique
    from approach import ANCHOR
    done = folder/(tag+".done")
    if not done.exists() or done.read_text()!="finish":
        return
    until = time.monotonic()+4.
    link = done.with_suffix(".next")
    while not link.exists():
        now = time.monotonic()
        if now>=until or supervisor(done.with_suffix(".watch").read_text(),now)!="seen":
            return
        time.sleep(.01)
    key = link.read_text()
    now = time.monotonic()
    plan = load_plan(folder,key,now)
    route = json.loads((folder/(key+".route")).read_text(),object_pairs_hook=unique)
    count, elapsed = done.with_suffix(".rest").read_text().split()
    if (key==tag or not done.with_suffix(".released").exists()
            or supervisor(done.with_suffix(".watch").read_text(),now)!="seen"
            or not (int(count)>=6 and .4<=float(elapsed)<=2.5)
            or route.get("profile")!="destination_only" or route.get("trial") is not None
            or route["goal"] not in ANCHOR or route["cruise"]!=cruise
            or not 0<=now-route["accepted_at"]<1.25 or now>=until
            or (folder/(key+".done")).exists()
            or supervisor((folder/(key+".watch")).read_text(),now)!="seen"):
        raise ValueError("invalid handoff")
    return plan,route


def road_loop(folder, plan, route, mock, factory=None, resumed=False):
    from approach import ANCHOR
    cruise,goal = route["cruise"],route["goal"]
    trial = trial_options(route,cruise)
    if goal not in ANCHOR:
        raise ValueError("bad goal")
    run(folder, plan["run"], goal, cruise, mock=mock, join=trial in ("purple", "balance"),
        entry=trial in ("entry", "measure"), clockwise=route.get("direction") == "cw",
        departure=route.get("departure","home"),wrap=route.get("wrap",False),
        redirect_limit=route.get("redirect_limit"),factory=factory,
        resume_at=route["accepted_at"] if resumed else None)


def pivot_camera(folder, tag, pivot, follow):
    from contextlib import redirect_stderr
    import cv2
    from agv_system.jetson.vision import Camera
    cv2.setNumThreads(1)
    if follow is not None:
        from agv_system.jetson.runtime import NanoModel
        # Constructor runs reference inference. No TensorRT context switches.
        model = NanoModel(folder.parent/"jetson9d")
    cam = Camera()
    try:
        observe(cam,folder/(tag+".done"),pivot,time.monotonic,print,still,
                FIELD_YAW_GAIN[pivot["side"]])
        if follow is not None:
            next_leg = continuation(folder,tag,follow)
            if next_leg:
                plan,config = next_leg
                key = plan["run"]
                with (folder/(key+"-view.log")).open("x",buffering=1) as log, redirect_stderr(log):
                    camera(folder,folder/(key+".done"),plan,follow,None,config,(model,cam))
    finally:
        cam.close()


def pivot_loop(folder,tag,pivot,follow,mock):
    from contextlib import redirect_stderr
    robots = []

    def shared_robot():
        # Called only inside motor_lock, never when running the motor double.
        if not robots:
            from jetbot import Robot
            robots.append(Robot())
        return robots[0]

    cause = run(folder,tag,None,PWM,mock=mock,pivot=pivot,factory=shared_robot)
    if follow is None or cause!="finish":
        return
    # The first lease loop returned and flushed its TRACE. No output between legs.
    (folder/(tag+".released")).touch(exist_ok=False)
    next_leg = continuation(folder,tag,follow)
    if next_leg:
        plan,config = next_leg
        with (folder/(plan["run"]+"-motor.log")).open("x",buffering=1) as log, redirect_stderr(log):
            road_loop(folder,plan,config,mock,shared_robot,True)


def main():
    from field_plan import load_plan, unique
    folder = ROOT/"phase11"
    mode, tag = sys.argv[1], sys.argv[-1]
    route = json.loads((folder/(tag+".route")).read_text(),object_pairs_hook=unique)
    cruise = float(sys.argv[-2])
    if not valid_cruise(cruise) or route.get("cruise") != cruise:
        raise SystemExit("invalid cruise")
    pivot = None
    if route.get("profile")=="pivot_only":
        from field_plan import topic
        topic(tag)
        follow = route.get("follow")
        fields = {"profile","pivot","cruise","run","accepted_at"}
        if follow is not None:
            if not valid_cruise(follow) or route["pivot"]["degrees"]!=180:
                raise SystemExit("invalid follow")
            fields.add("follow")
        if (set(route)!=fields or route["run"]!=tag
                or cruise!=PWM or not 0<=time.monotonic()-route["accepted_at"]<20.):
            raise SystemExit("invalid turn")
        pivot = checked_turn(route["pivot"])
        if mode=="camera":
            pivot_camera(folder,tag,pivot,follow)
            return
    else:
        if route.get("profile")!="destination_only":
            raise SystemExit("invalid profile")
        plan = load_plan(folder, tag, time.monotonic())
        print("PLAN", plan, file=sys.stderr)
        trial = trial_options(route, cruise)
        if mode=="camera":
            camera(folder, folder/(tag+".done"), plan, cruise, trial, route)
            return
    if mode == "road":
        if (Path.cwd() != ROOT or not (ROOT/"jetson9d/road.engine").is_file()
                or len(sys.argv) != 6 or sys.argv[2] != "--onsite-spotter"
                or not 0 <= time.monotonic()-float(sys.argv[3]) < 3):
            raise SystemExit("requires a fresh onsite test")
    elif mode != "mockroad":
        raise SystemExit("unknown mode")
    if pivot:
        pivot_loop(folder,tag,pivot,follow,mode=="mockroad")
        return
    road_loop(folder,plan,route,mode=="mockroad")


if __name__ == "__main__":
    main()
