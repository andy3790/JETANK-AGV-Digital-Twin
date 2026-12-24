"""Local one-shot coordinator. Replay never opens a motor, video or Docker."""
import argparse
from ast import literal_eval
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from uuid import uuid4

from agv_system.phase11.field_plan import topic, unique
from agv_system.phase11.lap_window import valid_cruise
from .positions import atomic
from .mat import estimate
from .session import FINAL, Mission, PREFIX
from .turn import PWM, checked_turn, specification
from .fastest import fastest, PADS


class Replay:
    """Recorded positions with simulated stop/zero, only on the replay topics."""
    def __init__(self, path):
        self.samples = [json.loads(line) for line in path.read_text().splitlines()]
        self.index, self.seq = 0, 0
        self.next = 0.

    def pump(self, m, now):
        if now < self.next:
            return
        self.next = now + (.12 if m.phase == "verifying" else .035)
        if m.phase == "stopping":
            m.returned(now, True, m.reason)
        if m.phase == "driving":
            if self.index >= len(self.samples):
                m.stop("end", now)
                return
            self.index += 1
        self.seq += 1
        m.position(now, now, self.seq, self.samples[max(0, self.index-1)])

    def close(self):
        pass


def proof(path):
    """The existing field worker records stop() returns, including exceptions."""
    with path.open() as stream:
        rows = [line[6:] for line in stream if line.startswith("TRACE ")]
    if len(rows) != 1:
        return False
    events = literal_eval(rows[0])
    return (len(events) >= 3 and events[0][:2] == ("stop_returned", "startup")
            and events[-1][:2] == ("stop_returned", "worker_exit") and events[-1][5:7] == (0., 0.)
            and all(e[:2] == ("set_motors_returned", "fresh_command") for e in events[1:-1]))


class Field:
    def __init__(self, tag, trial=None):
        import fcntl
        self.trial = trial
        self.base = Path(os.getenv("JETANK_AGV_ROOT") or Path.home() / "PJT").expanduser().resolve()
        if Path.cwd() != self.base:
            raise RuntimeError("start from the AGV project root")
        self.lock = (self.base / "edge9b/bridge.lock").open("rb")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.prepare(tag)
        subprocess.run(["sudo", "-n", "true"], check=True)

    def prepare(self, tag):
        topic(tag)
        self.prefix = "phase11/" + tag
        for ext in (".route", ".done", ".watch", ".local", ".rest", ".end", "-motor.log", "-view.log",
                    ".out", ".choice", ".target", ".released", ".next"):
            if Path(self.prefix+ext).exists():
                raise RuntimeError("new run ID required")
        self.watch = Path(self.prefix+".watch")
        self.proc, self.sent, self.terminal = None, None, False
        self.resume, self.paired = None, False

    def start(self, m, now):
        spec = m.active
        tag = Path(self.prefix).name
        if m.leg=="turn":
            if self.trial or m.ceiling<PWM:
                raise ValueError("invalid pivot profile")
            turn = checked_turn(spec) if m.pivot_only else specification(spec["pivot"],180)
            data = dict(profile="pivot_only",pivot=turn,run=tag,
                        accepted_at=now,cruise=PWM)
            if not m.pivot_only:
                self.paired = True
                data["follow"] = m.cruise
        else:
            route = dict(run=tag, green=spec["green"], red=spec["red"])
            if self.trial and (m.spec["goal"] != "home" or m.spec["mode"] != "auto"):
                raise ValueError("field trial requires automatic home")
            data = dict(plan=route, accepted_at=now, goal=spec["goal"], cruise=m.cruise,
                        profile="destination_only", trial=self.trial,
                        direction=spec.get("direction","ccw"),camera_host=getattr(self,"host",None),
                        departure=spec.get("origin","home"),wrap="home" in spec["path"][1:-1],
                        redirect_limit=m.ceiling if m.interactive and not m.target else None,
                        camera_session=m.camera_session)
        with open(self.prefix+".route", "x") as out:
            json.dump(data, out)
        if self.resume:
            # Publish last. Both workers require the new plan AND a post-rest echo.
            atomic(Path(self.resume+".next"),tag)
            self.resume = None
            return
        with open(self.prefix+".out", "x") as out:
            self.proc = subprocess.Popen(
                ["bash", "agv_system/phase12/drive.sh", tag, "--onsite-spotter", str(self.lock.fileno()),
                 str(float(data["cruise"]))],
                pass_fds=(self.lock.fileno(),), stdout=out, stderr=subprocess.STDOUT)

    def halt(self, reason):
        if not self.terminal:
            atomic(self.watch, "{} {}".format(time.monotonic(), reason))
            self.terminal = True

    def redirect(self,m):
        target = Path(self.prefix+".target")
        if not target.exists():
            atomic(target,"{} {}".format(m.target_time,m.target))
        ack = Path(self.prefix+".choice")
        if ack.exists():
            key,change,first = ack.read_text().split()
            if (key!=m.target or change not in ("direct","lap","pivot","late")
                    or (change!="late" and first not in PADS)):
                raise ValueError("invalid redirect receipt")
            m.change,m.via = change,first

    @staticmethod
    def intermediate(m):
        return not m.pivot_only and (m.leg=="turn" or
                (m.change=="pivot" and m.active is m.spec))

    def rested(self):
        path = Path(self.prefix+".rest")
        if path.exists():
            count,elapsed = path.read_text().split()
            return int(count)>=6 and .40<=float(elapsed)<=2.5
        return False

    def advance(self,m,now):
        # The previous motor loop has returned. Never chain on a stale
        # camera, cancellation or the previous leg's last heartbeat.
        if not self.rested():
            m.phase,m.reason,m.zero = "failed","rest",True
            return
        if m.leg=="turn":
            m.leg = "road"
        else:
            m.active = fastest(m.target,m.active.get("direction","ccw"),m.cruise,
                               origin=m.via,rolling=True,ceiling=m.ceiling)
            if not m.active["pivot"]:
                raise ValueError("unexpected turnaround")
            m.leg = "turn"
        previous, child = self.prefix, self.proc if self.paired else None
        Path(previous+".end").touch()
        self.prepare(uuid4().hex)
        if child is not None:
            self.resume,self.proc = previous,child
        self.after = now
        m.local_stage,m.pwm,m.braking,m.pose,m.pose_stamp = 0,0.,False,None,None
        m.camera_session = uuid4().hex

    def pump(self, m, now):
        if m.phase in FINAL:
            return
        m.tick(now)
        if m.phase == "verifying":
            if self.rested():
                m.phase = "arrived"
            return
        if m.phase == "driving":
            if m.echo<=getattr(self,"after",-1.):
                return
            if self.resume and self.proc.poll() is not None:
                m.stop("worker",now)
                return
            if m.change=="pending":
                self.redirect(m)
            local = Path(self.prefix+".local")
            if local.exists():
                stage, pwm, slow, *info = local.read_text().split()
                m.local_stage, m.pwm, m.braking = int(stage), float(pwm), bool(int(slow))
                if (len(info) == 3 and not getattr(self, "trial", None) and not m.spec.get("direction")
                        and not m.target and m.leg=="road"):
                    stamp, distance, delta = map(float, info)
                    if m.pose_stamp is None or stamp > m.pose_stamp:
                        m.pose_stamp = stamp
                        m.pose = estimate(m.spec, m.local_stage, distance, delta)
            if m.echo != self.sent:
                atomic(self.watch, "{} seen".format(m.echo))
                self.sent = m.echo
            if self.proc is None or self.resume:
                self.start(m, now)
            done = Path(self.prefix+".done")
            if done.exists():
                cause = done.read_text()
                if m.change=="pending":
                    self.redirect(m)
                    if m.change=="pending":
                        m.change = "late"
                if cause!="finish" or not self.intermediate(m):
                    m.stop(cause or "worker", now)
                elif not hasattr(self,"finishing"):
                    self.finishing = now
                elif now-self.finishing>4.:
                    m.stop("rest",now)
                if (m.phase=="driving" and self.paired
                        and Path(self.prefix+".released").exists() and self.rested()):
                    if self.proc.poll() is not None or not proof(Path(self.prefix+"-motor.log")):
                        m.stop("zero",now)
                    else:
                        del self.finishing
                        self.advance(m,time.monotonic())
                        return
        if m.phase == "stopping":
            self.halt(m.reason)
            if self.resume:
                atomic(Path(self.resume+".watch"),"{} cancel".format(now))
            if self.proc is None:
                # A cancellation can win between the START callback and pump().
                # No child ran, so there is no zero return to attest.
                m.phase = "stopped"
                return
        if self.proc is not None and self.proc.poll() is not None and m.phase in ("driving", "stopping"):
            ok, cause = False, ""
            try:
                last = self.resume or self.prefix
                cause = Path(last+".done").read_text()
                ok = self.proc.returncode == 0 and proof(Path(last+"-motor.log"))
            except (OSError, ValueError, SyntaxError, IndexError):
                pass
            m.pwm = 0. if ok else None
            if (m.phase=="driving" and ok and cause=="finish" and self.intermediate(m)
                    and not self.paired and not self.resume):
                if hasattr(self,"finishing"):
                    del self.finishing
                self.advance(m,time.monotonic())
                return
            m.returned(time.monotonic(), ok, cause)

    def close(self):
        try:
            if self.proc is not None:
                self.halt("closed")
                if self.resume:
                    atomic(Path(self.resume+".watch"),"{} cancel".format(time.monotonic()))
                self.proc.wait(timeout=115)
        finally:
            Path(self.prefix+".end").touch()
            self.lock.close()


def serve(client, broker, m, source):
    route = PREFIX + ("live/" if m.live else "replay/")
    def connected(c, _, flags, rc):
        if rc != 0:
            raise RuntimeError("broker rejected")
        c.subscribe(route+"cmd", 1)

    def receive(_, __, msg):
        if msg.retain or msg.topic != route+"cmd" or len(msg.payload) > 1024:
            return
        try:
            data = json.loads(msg.payload.decode("ascii"), object_pairs_hook=unique)
            if not isinstance(data, dict) or (data.get("op") != "echo" and msg.qos != 1):
                return
            m.command(data, time.monotonic())
        except (ValueError, TypeError, KeyError, RecursionError):
            return

    client.on_connect, client.on_message = connected, receive
    # Retry only the opening TCP handshake. Never re-enter serve after a
    # subscription, a command or any loss of an established session.
    for attempt in range(3):
        try:
            client.connect(broker, int(os.getenv("JETANK_BROKER_PORT", "1883")), 15)
            break
        except socket.timeout:
            if attempt == 2:
                raise
            print("Broker connect timeout, retrying before subscription", flush=True)
    next_status, phase, end = 0., None, None
    while True:
        if client.loop(timeout=.015):
            raise ConnectionError("broker lost")
        now = time.monotonic()
        m.tick(now)
        source.pump(m, now)
        if phase != m.phase or now >= next_status:
            data = m.report(now)
            if phase != m.phase:
                print(json.dumps(data), flush=True)
            phase, next_status = m.phase, now+.10
            if client.publish(route+"status", json.dumps(data), qos=0, retain=False).rc:
                raise ConnectionError("status link")
        if m.phase in FINAL:
            if end is None:
                end = now + 2.
            if now >= end:
                break
    return m.phase


def main():
    import paho.mqtt.client as mqtt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("broker")
    parser.add_argument("run")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--onsite-spotter", action="store_true")
    parser.add_argument("--pivot-only", action="store_true",
                        help="allow one Qt-approved visual pivot only, never drive a route")
    parser.add_argument("--cruise-pwm", type=float, default=.75,
                        help="normalized PWM in hundredths, 0.40 through 1.00")
    parser.add_argument("--max-pwm", type=float, default=1.,
                        help="upper bound on Qt choices for this session")
    parser.add_argument("--field-trial", choices=("balance", "purple", "baseline", "entry", "measure", "sample"),
                        help="supervised auto home, entry/measure start just before yellow")
    args = parser.parse_args()
    topic(args.run)
    live = args.onsite_spotter
    client = mqtt.Client(clean_session=True)
    if (not valid_cruise(args.cruise_pwm) or not valid_cruise(args.max_pwm)
            or (not args.pivot_only and args.cruise_pwm > args.max_pwm) or (args.field_trial and not live)
            or (args.pivot_only and (not live or args.field_trial or args.max_pwm<PWM))
            or (args.field_trial in ("balance", "measure", "sample") and args.cruise_pwm != .75)):
        parser.error("invalid field profile")
    source = Field(args.run, args.field_trial) if live else Replay(args.replay)
    if live:
        source.host = args.broker
    try:
        m = Mission(args.run, time.monotonic(), live, args.cruise_pwm, args.max_pwm,
                    fixed=bool(args.field_trial), pivot_only=args.pivot_only)
        if serve(client, args.broker, m, source) != "arrived":
            raise SystemExit(2)
    finally:
        source.close()
        client.disconnect()


if __name__ == "__main__":
    main()
