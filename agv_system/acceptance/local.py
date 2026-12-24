"""One pre-approved virtual segment. Never enables the 2B hardware path."""
from dataclasses import asdict, replace

from agv_system.control import Controller, Observation, StopReply, VerifiedMockSegment
from agv_system.storage import AGVStore
from agv_system.transport import AgvAdapter, ControlServer

from .cases import case, checkpoint
from .rig import check


def virtual(segment):
    return Controller("B", mock_max_pwm=.35, mock_segment=segment)


class Local:
    def __init__(self, store, trace, factory):
        self.store, self.trace = store, trace
        self.t = 0
        self.segment = VerifiedMockSegment(
            run_id="A",mission_id="M",environment_id="E",map_version="v1",
            segment_id="X-Y",checkpoint_id="Y",profile_id="slow",max_pwm=.25,
            max_silence_ms=900,mission_timeout_ms=3000,braking_ms=70,is_destination=True)
        self.edge = AgvAdapter(factory(self.segment))
        self.server = ControlServer(lambda:90000+self.t)
        self.screen = self.server.open_screen(operate=True,stop=True)
        self.records = []
        self.connect(store.boot_report("B",checks_ok=True,zero_confirmed=True))
        self.server.claim(self.screen,self.seen())
        self.step()
        self.server.echo(self.screen,self.seen())
        self.deadline = self.t + 900 - 70
        self.step()
        self.command("OPEN_RUN",run_id="A",environment_id="E",map_version="v1")
        self.command("SET_MODE",mode="AUTO")
        self.reply()
        self.command("START_AUTO",mission_id="M",max_pwm=.2,**checkpoint())
        for _ in range(3):
            self.observe()
        check(self.r.permit and self.s.state=="AUTO_ACTIVE",self.s)

    def collect(self,r):
        self.r, self.s = r,r.status
        self.trace.append(dict(agv_ms=self.t, state=self.s.state, epoch=self.s.drive_epoch,
                               authority=self.s.authority, remaining=self.s.remaining_local_ms,
                               permit=asdict(r.permit) if r.permit else None,
                               stop=asdict(r.stop) if r.stop else None, physical=self.s.physical_stop,
                               detected_ms=r.stop.requested_ms if r.stop else None,
                               permit_revoked_ms=self.t if r.stop and not r.permit else None,
                               physical_stop_ms=None,
                               events=[(e.type,e.reason) for e in r.records]))
        for e in r.records:
            self.store.record(e)
            self.records.append(e)
        for p in self.edge.outgoing():
            self.server.receive(p)

    def connect(self,*events):
        self.edge.prepare()
        self.server.connected()
        self.collect(self.edge.connected(self.t,*events))

    def seen(self):
        return self.server.view(self.screen)["seen"]

    def step(self,*events,dt=50):
        self.t += dt
        for p in self.server.outgoing():
            self.edge.receive(p)
        self.collect(self.edge.step(self.t,*events))

    def command(self,op,**fields):
        self.server.command(self.screen,self.seen(),op,**fields)
        self.step()
        check(self.r.acks and self.r.acks[0].result in {"ACCEPTED","APPLIED"},self.r.acks)

    def reply(self):
        check(self.r.stop and not self.r.permit,self.s)
        self.trace.append(dict(api_return_ms=self.t+1,stop_id=self.r.stop.stop_id))
        self.step(StopReply(self.r.stop.stop_id,"stop_returned"),dt=1)

    def observe(self,**changes):
        at = self.t+50
        obs = Observation("B","A","M",self.s.drive_epoch,at,at,True,
                          segment_confirmed=True,collision_state="CLEAR")
        self.step(replace(obs,**changes))

    def lose(self,stop):
        if stop:
            self.server.stop(self.screen)
            for p in self.server.outgoing():
                check(self.edge.receive(p),"STOP")
        self.t += 5
        self.trace.append(dict(cause="STOP+loss" if stop else "loss",injected_agv_ms=self.t))
        self.server.disconnected()
        before = self.s.drive_epoch
        self.collect(self.edge.disconnected(self.t))
        check(not self.r.permit and not self.s.session_id and self.s.drive_epoch>before,self.s)
        if stop:
            check(self.s.state=="STOPPING" and not any(e.type=="AUTO_LOCAL" for e in self.records),self.s)
            return
        self.local()
        self.observe()
        self.local()
        check(self.r.permit and self.r.permit.drive_epoch==self.s.drive_epoch,self.s)

    def local(self):
        check(self.s.state=="AUTO_LOCAL" and self.s.authority=="LOCAL"
              and self.s.mission_id=="M" and self.t+self.s.remaining_local_ms==self.deadline
              and (not self.r.permit or self.r.permit.expires_ms<=self.deadline),self.s)

    def execute(self,reason,fields):
        self.lose(reason=="STOP")
        if reason=="DESTINATION_REACHED":
            self.connect()
            self.local()
            self.observe()
            self.local()
            check(self.r.permit and not self.s.session_id,self.s)
            self.trace.append(dict(cause="arrive Y",injected_agv_ms=self.t+50))
            self.observe(arrived_checkpoint_id="Y")
        elif reason=="LOCAL_TIMEOUT":
            while self.t+50 < self.deadline:
                self.observe()
                self.local()
                check(self.r.permit,self.s)
            self.trace.append(dict(cause="expiry",injected_agv_ms=self.deadline))
            self.step(dt=self.deadline-self.t)
        elif reason!="STOP":
            self.trace.append(dict(cause=reason,injected_agv_ms=self.t+50))
            self.observe(**fields)
        check(self.s.state=="STOPPING" and not self.r.permit,self.s)
        check(reason=="STOP" or any(e.reason==reason for e in self.records),reason)
        self.reply()
        if not self.edge.connection_id:
            self.connect()
        for _ in range(4):
            self.observe()
            check(not self.r.permit and not self.s.mission_id and self.s.authority=="NONE"
                  and self.s.motor_output=="ZERO_CONFIRMED",self.s)
        check(sum(e.type=="RUNNING" for e in self.records)==1 and
              sum(e.type=="ACQUIRING" for e in self.records)==1, "새 임무")
        if reason=="DESTINATION_REACHED":
            check(any(e.type=="COMPLETED" for e in self.records),"도착 미확인")
        if reason=="STOP":
            check(any(e.type=="CANCELLED" for e in self.records),"취소 미확인")
        return f"{reason} → {self.s.state}, 재출발 0" + (
            f", 기한 {self.deadline} ms" if reason!="STOP" else "")


def register(factory=virtual):
    def bind(key,expected,reason,**fields):
        @case(key,expected,"2A/6B","가상 승인·허가 대역" if factory is virtual else "6B 연결 대역",setup=False)
        def test(root,trace):
            with AGVStore(root/"a",create=True) as store:
                return Local(store,trace,factory).execute(reason,fields)

    bind("16","재접속 후 기한 불변, 지정 Y 정지·새 임무 0","DESTINATION_REACHED")
    bind("17-branch","미확인 분기 차단","SEGMENT_UNCERTAIN",segment_confirmed=False)
    bind("17-path","경로 소실 차단","TRACK_LOST",path_ok=False)
    bind("17-sensor","센서 이상 차단","SENSOR_ERROR",sensor_ok=False)
    bind("17-expiry","제동 여유 차감한 기한에 정지","LOCAL_TIMEOUT")
    bind("18","동시 STOP 우선, 로컬 권한 생성 0","STOP")
