"""Latest-only observer on the Pi. No actuator path or write access to a mission."""
import socket
import threading
from time import monotonic
from .wire import PORT, unpack


class Observer:
    def __init__(self,port=PORT):
        self.session = self.latest = self.error = None
        self.request = self.comparison = None
        self.counter = 0
        self.stop = threading.Event()
        self.port = port
        self.worker = threading.Thread(target=self.run,daemon=True)
        self.worker.start()

    def run(self):
        try:
            from .floor import Floor,cv2
            cv2.setNumThreads(1)
            scope,prev,updated = None,0.,0.
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,65536)
                sock.bind(("",self.port))
                sock.settimeout(.15)
                while not self.stop.is_set():
                    request = self.request
                    if scope and request and request[0]==scope==self.session and not model.loop:
                        report = model.finish(request[1])
                        if self.session==scope and report:
                            self.comparison = scope,report
                            self.counter += 1
                            self.latest = scope,monotonic(),dict(model.scene(),revision=self.counter)
                    try:
                        data = sock.recv(24001)
                    except socket.timeout:
                        continue
                    sid = self.session
                    if not sid:
                        continue
                    try:
                        frame = unpack(data,sid)
                        if scope!=sid:
                            model,scope,prev,updated = Floor(),sid,0.,0.
                            self.comparison = None
                        if frame[1]<=prev or not model.add(*frame):
                            continue
                        prev = frame[1]
                        if monotonic()-updated >= .145:
                            sample = model.scene()
                            updated = monotonic()
                            self.counter+=1
                            self.latest = sid,updated,dict(sample,revision=self.counter)
                    except (ValueError,cv2.error,ArithmeticError):
                        continue
        except Exception as exc:
            self.error = str(exc)[:110]
            print("MAP_UNAVAILABLE",self.error,flush=True)

    def snapshot(self):
        data = self.latest
        if not data or self.session!=data[0]:
            return None
        return dict(data[2],stale=monotonic()-data[1]>.85)

    def close(self):
        self.session = None
        self.stop.set()
        self.worker.join(.35)
