"""v1.1 §7. Each fault gets a fresh pair of stores unless it tests recovery."""
from dataclasses import replace

from agv_system.control import StopReply
from agv_system.storage import CapacityError, RPiStore, directory_bytes, transfer
from agv_system.transport import Packet, SERVER, new_id

from .rig import Rig, check, denied

CASES = {}


def case(number, expected, owner, kind="합성·통합 대역", *, setup=True):
    def register(fn):
        def run(root, trace):
            if not setup:
                return fn(root, trace)
            with Rig(root, trace) as g:
                g.start()
                g.claim()
                g.open()
                return fn(g)
        check(number not in CASES, number)
        CASES[number] = expected, owner, kind, run
        return fn
    return register


def last(packets, name):
    return next(p for p in reversed(packets) if p.name == name)


def restart(g, side, retained=False):
    g.mark(side+" restart")
    if side == "RPi":
        g.gui.link(False)
        g.pi.close()
        for _ in range(12):
            g.tick(echo=False)
        g.server()
        check(not g.pi.can_open_run(), "대조 전 접수")
        g.gui.link(True)
        for _ in range(22):
            g.tick(echo=False)
            if g.snapshot()["current"]:
                break
    else:
        old = last(g.up, "status/availability")
        old_state = last(g.up, "status/state")
        old_start = last(g.down, "cmd/control")
        g.gui.receive(g.edge.offline())
        g.pi.disconnected()
        g.drive.close()
        g.a.close()
        g.vehicle()
        if retained:
            g.gui.receive(old)
            check(not g.gui.receive(replace(old_state, retain=True)), "retained state")
            check(not g.snapshot()["enabled"], "retained owner")
        g.connect()
        check(not g.edge.receive(replace(old_start, retain=True)), "retained control")
        g.edge.receive(old_start)
        g.tick(echo=False)
    check(g.snapshot()["current"] and not g.s.session_id and not g.s.mission_id, g.s)


@case("01","이전 run·retained로 자동 시작 및 비영 출력 0","2B/3A")
def startup(g):
    g.auto()
    start = len(g.outputs)
    restart(g, "AGV", True)
    g.stopped(start)
    check(not g.s.run_id and g.s.state == "STANDBY" and
          any(e.type == "INTERRUPTED" for e in g.records), g.s)
    return f"INTERRUPTED → {g.s.state}, 새 boot 비영 0"


@case("02","시작 전 AUTO_READY 정지 유지","2A/2B")
def ready(g):
    g.mode("AUTO")
    for _ in range(12):
        check(g.tick().state == "AUTO_READY" and not g.s.mission_id, g.s)
    g.stopped(0)
    return f"{g.s.state} 600 ms, 비영 0"


@case("03","2장 후 소실, 다시 연속 3장째에만 출력","2A/2B")
def reacquire(g):
    g.mode("AUTO")
    g.start_auto()
    for ok in [True,True,False,True,True]:
        g.path_ok = ok
        g.tick()
        g.stopped(0)
        check(g.s.state == "AUTO_ACQUIRE", g.s)
    g.tick()
    check(any(g.motor.pwm) and g.s.state == "AUTO_ACTIVE", g.s)
    return f"1~5 비영 0, 6번 {tuple(round(v,3) for v in g.motor.pwm)}"


@case("04","전환 중 늦은 이전 세대 추론 폐기","2B")
def late(g):
    g.auto()
    g.gate.clear()
    g.tick(wait=False)
    old = g.n
    start = len(g.outputs)
    g.mark("late inference")
    g.action("SET_MODE", mode="MANUAL")
    g.tick(wait=False)
    check(g.s.state == "STOPPING", g.s)
    g.gate.set()
    g.drive.wait_inference()
    g.tick()
    check(old in g.discards and g.s.state == "MANUAL_READY", g.s)
    g.stopped(start)
    return f"frame {old} 폐기, 전환 후 비영 0"


@case("05","기존 누름 차단, 중립과 새 누름 필요","4B/2A")
def held(g):
    denied(g.manual)
    g.mode("MANUAL")
    denied(g.manual)
    g.tick()
    g.stopped(0)
    g.press()
    return f"기존 누름 거부, 재무장 후 {g.s.state}"


@case("06","수동→자동 후 이전 수동 입력 폐기","3A/2A")
def old_manual(g):
    g.mode("MANUAL")
    g.press()
    old = last(g.down,"cmd/manual")
    start = len(g.outputs)
    g.mode("AUTO")
    g.edge.receive(old)
    g.tick()
    g.stopped(start)
    check(g.s.state == "AUTO_READY" and not g.s.mission_id and g.edge.drops, g.s)
    return f"{g.s.state}, {dict(g.edge.drops)}"


@case("07","echo 중에도 입력 tick+150 ms 만료, 재누름 차단","2B/4B")
def expiry(g):
    g.mode("MANUAL")
    g.press()
    g.mark("manual silence")
    start = len(g.outputs)
    due = g.t - 50 + 150
    check(g.drive.result.permit.expires_ms == due, "원래 tick")
    g.tick()
    check(any(g.motor.pwm), "조기 만료")
    g.tick()
    check(g.s.link_ok and g.t == due and g.outputs[start].ms == due, g.s)
    denied(g.manual)
    g.edge.receive(last(g.down,"cmd/manual"))
    g.tick()
    g.stopped(start)
    return f"{due} ms 정지, echo 유지, 재출발 0"


GUI_CLOSE = "08-GUI-close"
GUI_SILENT = "08-GUI-silent"


def gui_outage(g, *, close):
    g.auto()
    view = g.snapshot()
    key, handle = g.key, g.gui.screens[g.key].handle
    run, mission, connection = g.s.run_id, g.s.mission_id, g.s.connection_id
    check(view["owner"] and view["enabled"] and g.s.authority == "REMOTE"
          and g.s.loss_policy == "STOP" and mission and any(g.motor.pwm), g.s)
    echo = last(g.down, "link/echo").read(SERVER)
    issued = next(c["agv_ms"] for c in reversed(g.trace) if c.get("tick") == echo["tick_id"])
    deadline = issued + 500
    t = g.t
    check(issued == g.last_echo and t + 50 < deadline, "echo 발급 시각")
    g.trace.append(dict(cause="CLOSE" if close else "GUI_SILENT", injected_agv_ms=t,
                        screen=g.screen_no, owner=view["owner"], pwm=g.motor.pwm,
                        last_echo_ms=issued, deadline_ms=deadline, mission=mission))
    if close:
        g.action("CLOSE")
        # Probe the retired key directly. Rig.action would first request a new snapshot.
        stale = dict(op="SET_MODE", mode="MANUAL", focus=1, seen=view["seen"])
        refusal = denied(lambda: g.gui.action(key, stale))
        denied(lambda: g.gui.control.view(handle))
        g.trace.append(dict(screen_event="closed", at_ms=g.t, owner=False,
                            rejected_op=stale["op"], old_request_rejected=refusal))
    # With silence the server still has a registered screen, but the client sends
    # nothing. Keep the camera, video producer, server and both adapters running.
    g.key = None
    start = len(g.outputs)
    first = len(g.trace)
    g.tick()
    if close:
        packets = [e for e in g.trace[first:] if e.get("downlink") == "cmd/stop"]
        check(len(packets) == 1 and packets[0]["received"], "GUI_CLOSED STOP 미전달")
        cmd = packets[0]["payload"]
        check(cmd["op"] == "STOP" and cmd["reason"] == "GUI_CLOSED", cmd)
        cid = cmd["command_id"]
        check(g.gui.control.acks.get(cid, {}).get("result") == "APPLIED", cmd)
        check(any(e.type == "CANCELLED" and e.mission_id == mission and e.reason == "GUI_CLOSED"
                  and e.occurred_ms == g.t for e in g.records), "기존 임무 취소 누락")
        g.stopped(start)
    else:
        while g.t < deadline:
            g.tick()
        check(not g.gui.control.view(handle)["owner"], "응답 소실 후 운영권 유지")
        g.trace.append(dict(screen_event="expired", at_ms=g.t, owner=False))

    # The first step writes zero. The next step in the same virtual cycle
    # consumes MotorDouble's reply for that request.
    cycles = [c for c in g.trace[first:] if "agv_ms" in c]
    stops = [c for c in cycles if c["stop"]]
    check(stops, "정지 요청 누락")
    stop = stops[0]
    at = stop["detected_ms"]
    reason = "GUI_CLOSED" if close else "ECHO_TIMEOUT"
    if close:
        check(at == t + 50 and stop is cycles[0], "첫 전달 주기 정지 누락")
    else:
        check(at <= deadline and not stop["session"], stop)
    check(("STOPPING", reason) in stop["events"] and not stop["permit"] and not stop["mission"]
          and any(o["stop_id"] == stop["stop"]["stop_id"] and o["ms"] == at
                  and not any(o["pwm"]) for o in stop["writes"])
          and at in stop["api_return_ms"], stop)
    check(g.s.motor_output == "ZERO_CONFIRMED" and g.s.run_id == run
          and g.s.drive_epoch == stop["stop"]["drive_epoch"] and not g.drive.result.stop, g.s)
    if close:
        check(g.s.state == "STANDBY" and g.s.link_ok, "GUI_CLOSED 응답 전 세션 만료")
    if not close:
        start = next(i for i,o in enumerate(g.outputs) if o.ms >= at)
        check(not g.s.session_id and not g.s.mission_id, g.s)
    while g.t < deadline + 100:
        g.tick()
    check(g.s.state == "LINK_LOST" and not g.s.session_id and not g.s.mission_id
          and g.s.connection_id == connection and g.gui.link_online, g.s)
    check(not any("gui_request" in e or e.get("downlink") == "link/echo"
                  for e in g.trace[first:]), "화면 중단 후 응답")

    g.screen()
    check(g.key != key and not g.snapshot()["owner"], "새 화면 권한 승계")
    g.trace.append(dict(screen_event="new", screen=g.screen_no, at_ms=g.t,
                        owner=g.snapshot()["owner"]))
    g.disconnect(broker=True)
    g.connect()
    for _ in range(22):
        g.tick()
        check(not g.snapshot()["owner"] and not g.s.session_id and not g.s.mission_id, g.s)
    view = g.snapshot()
    check(view["current"] and not view["enabled"] and g.s.connection_id != connection, g.s)
    replayed = sum(e.type in {"ACQUIRING","RUNNING"} and e.occurred_ms > t for e in g.records)
    check(all(c["permit"] is None and c["mission"] is None for c in g.trace[first:]
              if c.get("agv_ms", -1) >= at), "정지 뒤 허가 또는 임무 재생성")
    g.trace.append(dict(screen_event="reconnected", screen=g.screen_no, at_ms=g.t,
                        owner=view["owner"], enabled=view["enabled"], restarts=replayed,
                        nonzero=sum(any(o.pwm) for o in g.outputs[start:])))
    check(not replayed, "임무 재실행")
    g.stopped(start)
    return f"{t} ms 주입 → {at} ms {reason} 정지·응답, 운영권 해제, 재출발 0"


@case(GUI_CLOSE, "CLOSE 직후 첫 주기 GUI_CLOSED 정지·임무 취소, 권한 승계 0", "4B/3A/2A/2B")
def gui_close(g):
    return gui_outage(g, close=True)


@case(GUI_SILENT, "화면 응답 소실, 마지막 echo 발급 +500 ms 이내 차단·권한 해제", "4B/3A/2A/2B")
def gui_silent(g):
    return gui_outage(g, close=False)


def outage(g, cause):
    g.auto()
    g.mark(cause)
    old = g.s.session_id
    t = g.t
    if cause in ("Wi-Fi","broker"):
        g.disconnect(broker=cause=="broker")
        check(not g.snapshot()["current"] and not g.snapshot()["zero_confirmed"], "미확인 표시")
    elif cause == "server":
        g.gui.link(False)
    for _ in range(12):
        g.tick(echo=False)
    start = next(i for i,o in enumerate(g.outputs) if o.ms >= t and not any(o.pwm))
    zero = g.outputs[start].ms
    check(zero <= min(t+500,g.last_echo+500) and not g.s.session_id and not g.s.mission_id, g.s)
    check(sum(e.type=="RUNNING" for e in g.records)==1, "중복 시작")
    if cause in ("Wi-Fi","broker"):
        g.connect()
    elif cause == "server":
        g.gui = type(g.gui)(clock=lambda: g.t+90000, max_pwm=.35)
        g.screen()
        g.gui.link(True)
    for _ in range(22):
        g.tick(echo=False)
    check(g.snapshot()["current"] and not g.snapshot()["owner"] and g.s.session_id != old, g.s)
    g.stopped(start)
    return f"{cause} +{zero-t} ms, {g.s.state}, 재출발 0"


for fault in ("server","Wi-Fi","broker"):
    case("08-"+fault, "승인 없는 자동 운행 500 ms 이내 차단, 복구 시 정지",
         "3A/4B/2A")(lambda g, cause=fault: outage(g,cause))


@case("09","QoS1 중복·역순·옛 tick·잘못된 세션, 시작 1회·기한 불변","3A/2A")
def replay(g):
    g.mode("AUTO")
    mode = last(g.down,"cmd/control")
    for _ in range(10):
        g.tick()
    g.action("START_AUTO")
    start = last(g.gui.outgoing(),"cmd/control")
    data = start.read(SERVER)
    stale = Packet.make(start.name, data | dict(command_id=new_id(), tick_id=mode.read(SERVER)["tick_id"]))
    wrong = Packet.make(start.name, data | dict(command_id=new_id(), session_id=new_id()))
    for p in (wrong, stale, start, start, mode):
        check(p.qos == 1 and g.edge.receive(p), "QoS")
    g.tick()
    reasons = [g.gui.control.acks[p.read(SERVER)["command_id"]]["reason"] for p in (wrong,stale)]
    check(reasons == ["BAD_SESSION","STALE_TICK"], reasons)
    for _ in range(3):
        g.tick()
    p = g.drive.result.permit
    check(p and any(g.motor.pwm), g.s)
    for packet in (start,mode,start):
        g.edge.receive(packet)
    g.edge.step(g.t)
    g.collect()
    check(g.drive.result.permit == p and sum(e.type=="RUNNING" for e in g.records)==1
          and sum(e.type=="ACQUIRING" for e in g.records)==1, "중복 시작 또는 연장")
    return f"{reasons}, RUNNING 1, 만료 {p.expires_ms} 유지"


@case("10","전환 중 STOP·잠금·단절, 예정 모드 취소와 금지 유지","3A/2A")
def simultaneous(g):
    g.auto()
    start = len(g.outputs)
    g.action("SET_MODE",mode="MANUAL")
    g.tick(wait=False)
    check(g.s.pending_mode=="MANUAL", g.s)
    g.mark("simultaneous stop lock disconnect")
    for op in ("STOP","LOCK_STOP"):
        g.action(op)
        check(g.edge.receive(last(g.gui.outgoing(),"cmd/stop")),op)
    g.disconnect()
    g.tick()
    check(set(g.s.inhibits) >= {"LINK_LOST","STOP_LOCKED"} and not g.s.pending_mode
          and g.a.stats()["locked"], g.s)
    g.stopped(start)
    return str(g.s.inhibits)


@case("11","정지 응답 유실·이전 ACK, 300 ms 후 FAULT와 정지 미확인","2B/4B")
def no_reply(g):
    g.auto()
    old = next(o.stop_id for o in g.outputs if o.stop_id)
    g.motor.auto_reply = False
    start = len(g.outputs)
    g.action("SET_MODE", mode="MANUAL")
    g.mark("stop reply loss")
    g.tick()
    due = g.drive.result.stop.deadline_ms
    g.motor.reply(StopReply(old,"stop_returned"))
    while g.t < due:
        check(g.s.state=="STOPPING", g.s)
        g.tick()
    g.stopped(start)
    check(g.edge.drops["STALE_STOP"] and g.s.state=="FAULT" and
          g.snapshot()["state"]["motor_output"]=="UNKNOWN" and not g.snapshot()["zero_confirmed"], g.s)
    return f"{due} ms FAULT, STALE_STOP, UNKNOWN"


@case("12","표시만 동결, 수동 차단 후 새 표시·중립 요구","3B/4B/2A")
def freeze(g):
    g.mode("MANUAL")
    g.press()
    g.mark("display freeze")
    g.freeze = True
    frame = g.snapshot()["video_id"]
    for _ in range(6):
        g.manual()
        g.tick()
    check(g.s.link_ok and not any(g.motor.pwm) and g.snapshot()["video_id"] is None, g.s)
    denied(g.manual)
    start = len(g.outputs)
    g.tick()
    g.freeze = False
    g.tick()
    check(g.snapshot()["video_id"] > frame, "새 영상")
    if g.s.state != "MANUAL_READY":
        g.mode("MANUAL")
    denied(g.manual)
    g.stopped(start)
    g.press()
    return f"표시 {frame} 만료, 재확인·중립 후 {g.s.state}"


@case("13","미지원 MOVE_TO_AREA·로컬 정책 거부, 충돌 미탑재","2A/4B")
def unsupported(g):
    g.mode("AUTO")
    control = g.gui.control
    handle = g.gui.screens[g.key].handle
    for fields in (dict(task="MOVE_TO_AREA",loss_policy="STOP"), checkpoint()):
        cid = control.command(handle,control.view(handle)["seen"],"START_AUTO",
                              mission_id=new_id(),max_pwm=.2, **fields)
        g.tick()
        check(control.acks[cid]["reason"]=="UNSUPPORTED_CAPABILITY",control.acks[cid])
    check(g.snapshot()["state"]["collision_state"]=="NOT_AVAILABLE",g.s)
    g.stopped(0)
    return "UNSUPPORTED_CAPABILITY ×2, NOT_AVAILABLE"


def checkpoint():
    return dict(task="TO_CHECKPOINT",loss_policy="TO_CHECKPOINT",segment_id="X-Y",
                checkpoint_id="Y",profile_id="slow",map_version="v1",
                max_silence_ms=900,mission_timeout_ms=3000)


def pending(store):
    return dict(store.db.execute("""
        SELECT item_id,body FROM items JOIN outbox USING(item_id) WHERE confirmed IS NULL
    """))


@case("14","원격 장애·지연 중 수동 유지, 확인 전 보존 후 재시도","4A/4B")
def internet(g):
    g.cloud.failure = "OFFLINE"
    g.mark("internet only")
    g.mode("MANUAL")
    g.press()
    before = pending(g.pi)
    for _ in before:
        check(g.pi.upload_one(g.cloud) is False,"OFFLINE")
        g.manual()
        g.tick()
    check(g.pi.upload_one(g.cloud) is None and g.pi.maintain()==0
          and before==pending(g.pi) and g.pi.stats()["warnings"]=={"OFFLINE":len(before)}, "재시도 간격")
    g.wall += 1
    g.cloud.failure = None
    job = g.pi.next_upload()
    result = transfer(g.cloud,job)
    for _ in range(4):
        g.manual()
        g.tick()
        check(any(g.motor.pwm) and g.s.link_ok, g.s)
    check(g.pi.maintain()==0 and before==pending(g.pi), "확인 전 삭제")
    check(g.pi.finish_upload(result) and g.pi.maintain()==1, "재시도")
    return f"{len(before)}건 보존, 응답 200 ms 지연 중 수동 유지, 1건 확인·회수"


def reboot_lock(g, side):
    g.auto()
    start = len(g.outputs)
    g.action("LOCK_STOP")
    g.tick()
    g.tick()
    check(g.s.state=="STOP_LOCKED" and g.a.stats()["locked"] and g.snapshot()["zero_confirmed"],g.s)
    restart(g,side)
    check("STOP_LOCKED" in g.s.inhibits and g.a.stats()["locked"], g.s)
    g.recover()
    check(not g.a.stats()["locked"],"잠금 해제 저장")
    g.stopped(start)
    return f"{side} 잠금 유지 → {g.s.state}, 비영 0"


@case("19-power","원격 저장 후 로컬 확인 직전 재시작, 동일 ID 재조회·중복 0","4A")
def power(g):
    before = pending(g.pi)
    job = g.pi.next_upload()
    key = job.item["item_id"]
    check(transfer(g.cloud,job).fingerprint==job.fingerprint, "원격 저장")
    g.pi.close()
    g.pi = g.store(RPiStore,False)
    check(g.pi.maintain()==0 and pending(g.pi)==before,"미확인 삭제")
    again = g.pi.next_upload()
    check(again == job and g.pi.finish_upload(transfer(g.cloud,again)), "원격 재확인")
    check(g.cloud.put_count==1 and list(g.cloud.documents)==[key] and g.pi.maintain()==1, key)
    return f"{key[:12]} 재조회, put 1회, 미확인 삭제 0"


@case("20","양쪽 80/90/95% 선택 중단·축약·접수 보류, 쓰기 실패 경고·정지","4A/4B")
def pressure(g):
    g.auto()
    run = g.s.run_id
    g.cloud.failure = "OFFLINE"
    check(g.pi.upload_one(g.cloud) is False,"offline")
    orig = pending(g.pi)
    g.a.maintain()  # Reclaim confirmed payloads before sizing the pressure file.
    for t in (50,1050,10050):
        g.a.sample(run,"speed",t,1)
    for pct, stage in ((80,"NO_OPTIONAL"),(90,"COMPACT"),(95,"HOLD"),(100,"HOLD")):
        for store in (g.a,g.pi):
            path = store.root/"synthetic.log"
            with path.open("wb") as stream:
                stream.truncate((store.limits.budget_bytes*pct+99)//100-directory_bytes(store.root))
            stats = store.stats()
            g.trace.append(dict(pressure=pct, stats=stats))
            check(stats["stage"]==stage and stats["used_bytes"]<=stats["limit_bytes"],stats)
        if pct==80:
            try:
                g.a.attach(run,12,b"image")
            except CapacityError:
                pass
            else:
                raise AssertionError("선택 기록 허용")
        if pct==90:
            # Freeze ordinary windows while pressure is still at 90%, before reclamation.
            check(g.a.flush_stats(run,before_ms=0), "축약")
            check(g.a.stats()["compacted_count"]==1 and g.a.stats()["staged_windows"]==2,g.a.stats())
        if pct==95:
            check(not g.a.flush_stats(run) and not g.a.can_open_run("B")
                  and not g.pi.can_open_run("B"),"HOLD")
        check(g.s.state=="AUTO_ACTIVE" and any(g.motor.pwm), g.s)
    start = len(g.outputs)
    g.mark("write failure")
    g.full = True
    g.action("STOP")
    for _ in range(5):
        g.tick(sync=False)
    g.stopped(start)
    stats = g.snapshot()["storage"]["agv"]
    check(g.errors and stats["last_error"] and stats["possible_loss_count"]
          and pending(g.pi)==orig and g.s.motor_output=="ZERO_CONFIRMED",stats)
    for store in (g.a,g.pi):
        check(directory_bytes(store.root)<=store.limits.budget_bytes,"예산 초과")
    return f"양쪽 4단계, 10초 2창, 기록 실패 {len(g.errors)}건 표시, 정지 확인"


@case("21","오프라인 A 종료, B 주행 중 A 업로드·제어 분리","4A/4B/3A")
def two_runs(g):
    g.cloud.failure = "OFFLINE"
    g.auto()
    first, mission = g.s.run_id, g.s.mission_id
    check(g.pi.upload_one(g.cloud) is False,"offline")
    g.action("STOP")
    g.tick()
    check(g.s.run_id==first and not g.s.mission_id,"STOP 경계")
    g.action("END_RUN")
    g.tick()
    check(g.pi.progress(first)["outcome"]=="RUN_ENDED",g.pi.progress(first))
    second = g.open()
    g.auto()
    check(first!=second and g.s.mission_id!=mission and not g.cloud.documents,"run 분리")
    identity = (second,g.s.mission_id,g.s.drive_epoch)
    g.mark("restore internet")
    g.wall += 2
    g.cloud.failure = None
    sent = 0
    while job := g.pi.next_upload():
        if job.run_id==first:
            sent += 1
        check(g.pi.finish_upload(transfer(g.cloud,job)),job.run_id)
        g.tick()
        check(g.s.state=="AUTO_ACTIVE" and any(g.motor.pwm) and g.snapshot()["state"]["run_id"]==second
              and (g.s.run_id,g.s.mission_id,g.s.drive_epoch)==identity, g.s)
    check(sent==g.pi.progress(first)["final_seq"] and sent and g.pi.active_run==second,"A 누락")
    g.action("END_RUN")
    g.tick()
    for run in (first,second):
        progress = g.pi.progress(run)
        check(progress["outcome"]=="RUN_ENDED" and not progress["missing_ranges"],progress)
    check(sum(e.type=="RUNNING" for e in g.records)==2,"중복 시작")
    return f"A {first[:8]} {sent}건, B {second[:8]} 세대 {identity[2]} 유지, 둘 다 종료"


def change(g,side):
    g.auto()
    old = g.s.run_id
    denied(lambda:g.action("OPEN_RUN",environment="new"))
    start = len(g.outputs)
    deadline = g.last_echo + 500
    mission = g.s.mission_id
    restart(g,side)
    if side=="RPi":
        # The AGV only detects server loss on remote lease expiry.
        for o in g.outputs[start:]:
            if not any(o.pwm):
                break
            check(o.until_ms <= deadline and o.permit.mission_id == mission, o)
            start += 1
        check(sum(e.type=="RUNNING" for e in g.records)==1, "재실행")
        check(g.s.run_id==old and g.pi.active_run==old and g.s.environment_id=="E",g.s)
        g.recover()
        denied(lambda:g.action("OPEN_RUN",environment="new"))
        g.action("END_RUN")
        g.tick()
    else:
        check(not g.s.run_id and g.pi.active_run is None,g.s)
        g.claim()
    end = g.pi.progress(old)["outcome"]
    check(end==("INTERRUPTED" if side=="AGV" else "RUN_ENDED"),end)
    check(g.open("new")!=old and g.pi.active_run==g.s.run_id,"환경 변경")
    g.stopped(start)
    return f"{side} {end} 대조 후 {g.s.environment_id}, 재실행 0"


for device in ("AGV","RPi"):
    case("15-"+device,"재시작 후 잠금 유지, RESET 상한 STANDBY","2A/4A/4B")(
        lambda g,side=device: reboot_lock(g,side))
    case("22-"+device,"작업 중 환경 변경 거부, 재시작·경계 대조 후만 허용","4A/4B")(
        lambda g,side=device: change(g,side))


@case("20-idle","유휴 상태에서도 양쪽 95% 신규 접수 보류","4A/4B",setup=False)
def idle_pressure(root,trace):
    with Rig(root,trace) as g:
        g.start()
        g.claim()
        g.tick()  # First periodic storage telemetry arrives at 200 ms.
        check(g.snapshot()["storage"]["can_open"], "초기 유휴 접수 불가")
        for store in (g.a,g.pi):
            check(store.can_open_run("B"),"기준 접수 불가")
            size = (store.limits.budget_bytes*95+99)//100-directory_bytes(store.root)
            with (store.root/"offline.log").open("wb") as stream:
                stream.truncate(size)
            trace.append(dict(pressure=95,stats=store.stats()))
            check(store.stage=="HOLD" and not store.can_open_run("B"),store.stats())
            for _ in range(5):
                g.tick()
            denied(lambda:g.action("OPEN_RUN",environment="B"))
            check(not g.s.run_id and not g.snapshot()["storage"]["can_open"],g.s)
        g.stopped(0)
        return "양쪽 HOLD, 신규 OPEN_RUN 거부"
