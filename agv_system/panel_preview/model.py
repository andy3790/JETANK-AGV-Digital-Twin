"""Local-only preview state, measured floor texture, simulated motion and discovery."""
from datetime import datetime
from math import atan2, cos, sin, dist, pi, hypot
from pathlib import Path
import json
import os

from agv_system.phase12.fastest import PADS, fastest

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = Path(os.getenv("JETANK_PREVIEW_DATA") or ROOT/"demo"/"sample_data")
SYNTHETIC = (SAMPLE_DIR / "synthetic-scene.json").is_file()
SCENE = SAMPLE_DIR / ("synthetic-scene.json" if SYNTHETIC else "align22bcw-closure.json")
SLOTS = ROOT/".local"/"preview"/("synthetic" if SYNTHETIC else "maps")
NAMES = dict(home="노랑", orange="주황", green="초록", purple="보라", blue="파랑", red="빨강")
COLORS = dict(home="#ffcb39",orange="#ff8b35",green="#34d99b",purple="#bf95ff",blue="#4da2ff",red="#ff626b")
ACTIONS = dict(forward="전진",back="후진",left="좌회전",right="우회전",auto="주행 중",pivot="회전 중",
               road="주행 중")
GRID = 72


def sample():
    source = json.loads(SCENE.read_text(encoding="utf8"))
    if SYNTHETIC and source.get("source") != "jetank-synthetic-v1":
        raise ValueError("Unexpected synthetic scene format")
    scene = source["after"]
    # Align the clock-wise log with the orientation of the operator panel.
    def orient(p):
        return [1-p[0],1-p[1]]
    return dict(texture=scene["texture"], path=[orient(p) for p in scene["path"]],
                centers={z["key"]:orient(z["center"]) for z in scene["zones"]},
                surface={z["key"]:[orient(p) for p in z["polygon"]] for z in scene["zones"]})


def angle(a):
    return (a+pi)%(2*pi)-pi


class Drive:
    synthetic = SYNTHETIC

    def __init__(self,slots=SLOTS):
        self.slots=slots
        self.history=[]
        self.pwm=75
        self.online=True
        self.revision=0
        self.data=sample()
        self.reset(True)

    def log(self,text):
        self.history.insert(0,(datetime.now().strftime("%H:%M:%S"),text))
        del self.history[50:]

    def reset(self,known):
        self.manual=True
        self.motion=self.goal=self.plan=None
        self.approved=False
        self.track=self.data["path"]
        self.centers=self.data["centers"]
        self.stops={k:self.closest(p) for k,p in self.centers.items()}
        self.cells=set(range(GRID*GRID)) if known else set()
        self.seen=set(PADS) if known else set()
        self.trail=[]
        self.sweeps=0
        self.relocate("home","ccw")
        self.revision+=1

    def closest(self,pos):
        return min(range(len(self.track)),key=lambda i:dist(self.track[i],pos))

    def direction(self,i,step=1):
        a,b=self.track[(i-2*step)%len(self.track)],self.track[(i+2*step)%len(self.track)]
        return atan2(b[1]-a[1],b[0]-a[0])

    def relocate(self,k,direction):
        self.stop()
        self.goal=self.plan=None
        self.position=self.track[self.stops[k]]
        self.yaw=self.direction(self.stops[k],1 if direction=="cw" else -1)
        self.trail=[]
        self.scan()

    @property
    def nearest(self):
        return min(PADS,key=lambda k:dist(self.position,self.centers[k]))

    @property
    def heading(self):
        a=self.direction(self.closest(self.position))
        return "cw" if cos(a-self.yaw)>0 else "ccw"

    @property
    def location(self):
        key=self.nearest
        return NAMES[key]+(" 부근" if dist(self.position,self.centers[key])>.055 else "")

    def stop(self,why="정지"):
        if self.motion:
            self.log(why)
        self.approved=False
        self.motion=None
        self.route=[]
        self.remaining=0
        self.laps=0

    def set_mode(self,manual):
        self.stop("모드 전환으로 정지")
        self.manual=manual
        self.plan=self.goal=None
        self.log("수동 조작" if manual else "자동 주행")

    def speed(self,n):
        if not self.manual and self.motion:
            return
        self.pwm=max(40,min(100,round(n)))
        self.approved=False
        if self.plan:
            self.preview(self.goal)

    def outputs(self):
        v=self.pwm/100
        if self.motion in ("pivot","left","right"):
            a=-.44 if self.motion=="pivot" else v*(1 if self.motion=="right" else -1)
            return a,-a
        a=v if self.motion in ("forward","auto","road") else -v if self.motion=="back" else 0.
        return a,a

    def hold(self,key):
        if not self.online or not self.manual or self.motion or key not in ("forward","back","left","right"):
            return
        self.motion=key
        self.log(ACTIONS[key]+"  ·  PWM %.2f"%(self.pwm/100))

    def scan(self):
        x,y=self.position
        dx,dy=cos(self.yaw),sin(self.yaw)
        def visible(a,b):
            d=hypot(a-x,b-y)
            return d<.076 or (d<.187 and (a-x)*dx+(b-y)*dy>d*.65)
        if len(self.cells)<GRID*GRID:
            for j in range(max(0,int(y*GRID)-14),min(GRID,int(y*GRID)+15)):
                for i in range(max(0,int(x*GRID)-14),min(GRID,int(x*GRID)+15)):
                    if visible((i+.5)/GRID,(j+.5)/GRID):
                        self.cells.add(j*GRID+i)
        for k,p in self.centers.items():
            if k not in self.seen and visible(*p):
                self.log(NAMES[k]+" 구역 발견")
                self.seen.add(k)
        if not self.trail or dist(self.trail[-1],self.position)>.004:
            self.trail.append(self.position)
            self.trail=self.trail[-400:]
        self.sweeps+=1

    def preview(self,key):
        if self.motion or (key is not None and key not in self.seen):
            return False
        origin=self.nearest
        if key==origin and dist(self.position,self.centers[key])<.055:
            return False
        self.manual=False
        self.approved=False
        self.goal=key
        start=self.closest(self.position)
        if key is None:
            step=1 if self.heading=="cw" else -1
            order=[k for k in sorted(PADS,key=lambda k:(step*(self.stops[k]-start))%len(self.track)) if k!=origin]
            self.plan=dict(direction=self.heading,pivot=None,seconds=9+30*.75/(self.pwm/100),
                           path=[origin]+order+[origin])
            count=len(self.track)
        else:
            if key==origin:
                # A short return to the pad immediately behind us.
                delta=(self.stops[key]-start)%len(self.track)
                direction="cw" if delta<len(self.track)/2 else "ccw"
                pivot=direction!=self.heading
                self.plan=dict(direction=direction,pivot="LEFT" if pivot else None,seconds=17 if pivot else 10,path=[key])
            else:
                self.plan=fastest(key,self.heading,self.pwm/100,origin=origin)
            step=1 if self.plan["direction"]=="cw" else -1
            count=((self.stops[key]-start)*step)%len(self.track)
        self.route=[self.track[(start+step*i)%len(self.track)] for i in range(count+1)]
        return True

    def start_road(self):
        """No target or automatic arrival. Repeat one bounded lap until stopped."""
        if self.manual or self.motion or not self.online or self.plan or self.approved:
            return
        self.goal=None
        self.road_step=1 if self.heading=="cw" else -1
        self.road_start=self.closest(self.position)
        self.laps=0
        self.route=[self.track[self.road_start]]
        self.next_lap()
        self.motion="road"
        self.log("기본 도로 주행 시작")

    def next_lap(self):
        n=len(self.track)
        self.route.extend(self.track[(self.road_start+self.road_step*i)%n] for i in range(1,n+1))

    def proceed(self):
        if self.manual or self.motion or not self.online:
            return
        if not self.plan:
            return
        if not self.approved:
            self.approved=True
            self.log("경로 승인")
            return
        self.motion="pivot" if self.plan["pivot"] else "auto"
        self.remaining=pi if self.motion=="pivot" else 0
        self.log("자동 출발  ·  "+(NAMES.get(self.goal) or "한 바퀴 탐색"))

    def tick(self,dt):
        if not self.motion:
            return
        if not self.online or dt>.32:
            self.stop("입력 갱신 중단")
            self.plan=self.goal=None
            return
        step=dt*self.pwm/100
        if self.manual:
            if self.motion in ("left","right"):
                self.yaw+=step*(1 if self.motion=="right" else -1)*1.8
            else:
                v=step*.108*(1 if self.motion=="forward" else -1)
                x,y=self.position
                pos=[x+cos(self.yaw)*v,y+sin(self.yaw)*v]
                if not (.13<pos[0]<.87 and .14<pos[1]<.86):
                    self.stop("시안 지도 경계에서 정지")
                    return
                self.position=pos
        elif self.motion=="pivot":
            da=min(dt*1.7,self.remaining)
            self.yaw-=da
            self.remaining-=da
            if self.remaining<=0:
                self.motion="auto"
        else:
            travel=step*.155
            while travel>0 and self.route:
                p=self.route[0]
                length=dist(p,self.position)
                x,y=self.position
                if length>.0001:
                    self.yaw=atan2(p[1]-y,p[0]-x)
                if length<=travel:
                    self.position=self.route.pop(0)
                    travel-=length
                else:
                    self.position=[x+cos(self.yaw)*travel,y+sin(self.yaw)*travel]
                    break
            if not self.route and self.motion=="road":
                self.laps+=1
                self.next_lap()
            elif not self.route:
                self.stop((NAMES[self.goal]+" 도착" if self.goal else "탐색 완료"))
                self.plan=self.goal=None
        self.scan()

    def path(self,slot):
        if slot not in (1,2,3):
            raise ValueError("slot")
        return self.slots/("map%d.json"%slot)

    def save(self,slot):
        self.slots.mkdir(parents=True,exist_ok=True)
        path=self.path(slot)
        tmp=path.with_suffix(".tmp")
        payload=dict(version=1,saved=datetime.now().strftime("%Y.%m.%d  %H:%M"),map=self.data,
                     cells=sorted(self.cells),areas=sorted(self.seen),trail=self.trail)
        tmp.write_text(json.dumps(payload,separators=(",",":")),encoding="utf8")
        tmp.replace(path)
        self.log("관측 지도 %d 저장"%slot)

    def read(self,slot):
        file=self.path(slot)
        if not file.exists():
            return None
        if file.stat().st_size>500000:
            raise ValueError("size")
        raw=json.loads(file.read_text(encoding="utf8"))
        if (raw["version"]!=1 or raw["map"]!=sample() or not set(raw["areas"])<=set(PADS)
                or not raw["areas"] or not all(type(n)==int and 0<=n<GRID*GRID for n in raw["cells"])
                or not isinstance(raw["saved"],str) or not isinstance(raw["trail"],list)
                or not all(len(p)==2 and all(0<=v<=1 for v in p) for p in raw["trail"])):
            raise ValueError("map")
        return raw

    def restore(self,record,key,heading):
        if key not in record["areas"]:
            raise ValueError("unknown anchor")
        self.data=record["map"]
        self.reset(False)
        self.seen=set(record["areas"])
        self.cells=set(record["cells"])
        self.relocate(key,heading)
        self.log("지도 복원  ·  "+NAMES[key]+" 기준")
