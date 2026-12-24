"""Receipt loss at the broker boundary. Never remove pending entries in the probe."""
import gc
from queue import SimpleQueue
import tracemalloc

from agv_system.console.demo import DemoStorage, DrivePort, _simulate, drain
from agv_system.console.runtime import HistoryWorker
from agv_system.console.session import Console
from agv_system.control import Record
from agv_system.edge import DriveService, FrameFeed, MotorDouble
from agv_system.storage import AGVStore, RPiStore, encode
from agv_system.transport import AgvAdapter, EDGE, SERVER, Packet
from agv_system.transport.history import History

from .cases import case, pending
from .rig import check


class MeteredHistory(History):
    """Sample inside an iteration, including a packet immediately published."""
    def outgoing(self):
        self.sample()
        return super().outgoing()

    def take(self):
        self.sample()
        return super().take()

    def confirmed(self, *args):
        self.sample()
        return super().confirmed(*args)


def retained():
    gc.collect()
    stats = tracemalloc.take_snapshot().statistics("filename")
    return sum(s.size for s in stats if "/agv_system/transport/" in
               s.traceback[0].filename.replace("\\","/"))


class Loss:
    """Cooperative virtual clock. One yield resumes one 4B control iteration."""
    def __init__(self, root, a, pi, trace, demo, rolling):
        self.a, self.pi, self.trace = a, pi, trace
        self.demo, self.rolling = demo, rolling
        self.now = 0
        self.gui = Console(clock=lambda: 70000+self.now)
        self.storage = DemoStorage(root/"a", "B", self)
        self.worker = HistoryWorker(self.gui,root/"p",self)
        self.tx, self.rx = MeteredHistory(EDGE), MeteredHistory(SERVER)
        self.gui.control.history = self.rx
        self.tx.sample = self.rx.sample = self.sample
        self.peak = {}
        self.inject = None
        self.finished = False
        self.steps = self.experiment()

    def sample(self):
        counts = {side+"_"+k:len(getattr(h,k)) for side,h in (("AGV",self.tx),("RPi",self.rx))
                  for k in ("pending","inbox","outbox")}
        counts["AGV_sqlite"] = self.a.db.execute(
            "SELECT count(*) FROM outbox WHERE confirmed IS NULL").fetchone()[0]
        counts.update(work=self.worker.work.qsize(), done=self.worker.done.qsize(),
                      batches=self.storage.batches.qsize(), receipts=self.storage.receipts.qsize())
        for key,n in counts.items():
            self.peak[key] = max(self.peak.get(key,0), n)
        return counts

    def is_set(self):
        return self.finished

    def wait(self, _seconds):
        self.sample()
        try:
            next(self.steps)
        except StopIteration:
            self.finished = True
        self.sample()
        self.now += 50

    def inbox(self):
        # Simulated broker. The genuine HistoryWorker owns take/confirmed/outgoing.
        packets = self.worker.inbox()
        self.sample()
        if packets:
            check(len(packets)==1 and self.response is None, "unexpected reply")
            self.response = packets[0]
        if self.inject:
            packet, self.inject = self.inject, None
            return [packet]
        return []

    def send(self, batch):
        self.response = None
        if self.demo:
            self.storage.batches.put(batch)
            yield  # _simulate sends the batch
            yield  # HistoryWorker accepts it
            received = self.worker.work.get_nowait()
        else:
            self.tx.send_batch(batch)
            self.rx.inbox.extend(self.tx.outgoing())
            received = self.rx.take()
        check(received==batch, "원문 변경")
        saved = self.pi.receive(received)
        ids = saved["stored_ids"]
        check(ids==[self.key], saved)
        if self.demo:
            self.worker.done.put((received,ids))
            yield  # confirmed after SQLite commit
        else:
            self.rx.confirmed(batch["batch_id"],batch["run_id"],ids)
            self.response, = self.rx.outgoing()
        check(self.response.read(SERVER)["stored_ids"]==ids, "receipt")
        return self.response

    def deliver(self, packet, expected):
        if self.demo:
            self.inject = packet
            yield
            receipts = list(drain(self.storage.receipts))
        else:
            self.tx.inbox.append(packet)
            try:
                receipts = [self.tx.take()]
            except ValueError as exc:
                check(str(exc)=="unmatched receipt", exc)
                receipts = []
        applied = sum(self.a.apply_receipt(r) for r in receipts)
        check(applied==expected, f"receipt 반영 {applied}, 기대 {expected}")
        return len(receipts)

    def experiment(self):
        previous = None
        for i in range(7):
            late_trial = i == 6 and self.rolling
            self.peak = {}
            start = self.sample()
            self.key = self.a.record(Record(f"B:event:{i+1}","B","A","E","v1",None,2,1,
                                            "INHIBIT" if i else "RUN_OPENED","OK",i))
            batch = self.a.next_batch()
            body = batch["items"]
            raw = Packet.make("log/batch",batch).payload
            original = {self.key:encode(body[0])}
            ids, curve = [], []
            delayed = previous
            for attempt in range(1,21):
                if attempt > 1 and self.rolling:
                    batch = self.a.next_batch()
                ids.append(batch["batch_id"])
                check(batch["items"]==body and batch["run_id"]=="A","item 변경")
                if not self.rolling:
                    check(Packet.make("log/batch",batch).payload==raw,"원문 변경")
                response = yield from self.send(batch)
                curve.append(self.sample()["AGV_pending"])
                if attempt==1 and late_trial:
                    delayed = response
                check(not self.a.maintain() and pending(self.a)==original, "미확인 삭제")
                check(not self.pi.maintain() and len(pending(self.pi))==i+1
                      and pending(self.pi)[self.key]==original[self.key], "중복 저장/원문 삭제")
            check(len(set(ids))==(20 if self.rolling else 1),ids)
            forwarded = 0
            if delayed:
                for _ in range(2):
                    forwarded += yield from self.deliver(delayed,0)
                    check(pending(self.a)==original and self.sample()["AGV_sqlite"]==1,
                          "이전 응답으로 새 묶음 확정")
            check(forwarded == 0, "obsolete receipt reached SQLite")
            yield from self.deliver(response,1)
            yield from self.deliver(response,0)
            previous = response
            check(self.a.maintain()==1 and not pending(self.a), "동기화 누락")
            end = self.sample()
            if not i and not tracemalloc.is_tracing():
                tracemalloc.start()
            self.trace.append(dict(round=i,warmup=not i,run_id="A",item_id=self.key,
                                   batch_ids=ids,dropped=18 if late_trial else 19,accepted_attempt=20,
                                   supplemental=i==6, same_item_delay=late_trial,
                                   delayed_copies=2 if delayed else 0,old_to_sqlite=forwarded,
                                   incorrect_confirmations=0,duplicates=0,unconfirmed_deletions=0,
                                   start=start,peak=self.peak.copy(),after=end,curve=curve,
                                   transport_bytes=retained() if i else None))
            check(all(n==0 for k,n in end.items() if k!="AGV_pending"),end)
            for name, peak in self.peak.items():
                if name == "AGV_pending":
                    continue
                expected = int(self.demo or name not in {"work","done","batches","receipts"})
                check(peak==expected, f"{name} 최대 {peak}, 기대 {expected}")

    def run(self):
        if self.demo:
            feed, cycles = FrameFeed(), SimpleQueue()
            clock = lambda:self.now
            with DriveService("B", frames=feed, motor=MotorDouble(), records=cycles,
                              clock=clock, policy_factory=lambda: None) as drive:
                drive.start(locked=False,checks_ok=True)
                edge = AgvAdapter(DrivePort(drive))
                edge.history = self.tx
                _simulate(self.gui,self,self,None,self.storage,edge,feed,cycles,clock,"B")
        else:
            for _ in self.steps:
                raise AssertionError("unexpected scheduling")
        rows = self.trace[1:6]
        check(len(rows)==5,"반복 누락")
        counts = [row["after"]["AGV_pending"] for row in rows]
        peaks = [row["peak"]["AGV_pending"] for row in rows]
        excess = any(row["after"]["AGV_pending"] or row["peak"]["AGV_pending"]>1
                     for row in self.trace)
        result = f"AGV pending 최대 {max(peaks)}, 동기화 후 {counts}, SQLite 0"
        check(not excess,result)
        return result


def probe(root,trace,demo,rolling):
    with AGVStore(root/"a",create=True) as a, RPiStore(root/"p",create=True) as pi:
        a.boot_report("B",checks_ok=True,zero_confirmed=True)
        active = tracemalloc.is_tracing()
        try:
            return Loss(root,a,pi,trace,demo,rolling).run()
        finally:
            if not active:
                tracemalloc.stop()


RECEIPT_CASES = ("19-demo-same", "19-demo-new", "19-direct-same", "19-direct-new", "19-power")


for integrated in (True,False):
    for renew in (False,True):
        key = "19-"+("demo" if integrated else "direct")+("-new" if renew else "-same")
        case(key,"19회 유실 후 20번째 확정, 중복·오확정 0, pending ≤1→0",
             "3A/4B" if integrated else "3A",
             "4B 통합 대역" if integrated else "직접 대조",setup=False)(
            lambda root,trace,d=integrated,r=renew:probe(root,trace,d,r))
