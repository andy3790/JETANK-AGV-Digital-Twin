"""Best-effort, one-way, bounded front camera telemetry. No command channel."""
from collections import deque
import math
import socket
import struct
import threading
import time

HEADER = struct.Struct("!4s32sIdff")
PORT = 8097


def unpack(data, session):
    if not HEADER.size < len(data) <= 24000:
        raise ValueError("frame length")
    magic,sid,seq,t,s,w = HEADER.unpack_from(data)
    if (magic != b"JTF2" or sid != session.encode("ascii") or seq < 1
            or not all(math.isfinite(v) for v in (t,s,w)) or t<0 or not 0<=s<160 or abs(w)>500):
        raise ValueError("frame scope")
    return seq,t,s,w,data[HEADER.size:]


class Sender:
    """The camera thread only replaces the latest array reference."""
    def __init__(self, endpoint, session):
        self.ready = deque(maxlen=1)
        self.s = self.w = self.sent = 0.
        self.prev = None
        self.active = bool(endpoint and session)
        if self.active:
            threading.Thread(target=self.run,args=(endpoint,session),daemon=True).start()

    def push(self, index, t, bgr, pwm):
        if not self.active:
            return
        if self.prev:
            stamp,l,r = self.prev
            dt = min(.20,max(0.,t-stamp))
            self.s += max(0.,(l+r)*.5)*dt
            self.w += (l-r)*dt
        self.prev = (t,*(pwm or (0.,0.)))
        if t-self.sent >= .072:
            self.sent = t
            self.ready.append((index,t,self.s,self.w,bgr))

    def run(self, endpoint, session):
        import cv2
        try:
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
                sock.setblocking(False)
                dest = (socket.gethostbyname(endpoint),PORT)
                while self.active:
                    if not self.ready:
                        time.sleep(.008)
                        continue
                    i,t,s,w,frame = self.ready.pop()
                    if frame.shape != (224,224,3) or time.monotonic()-t > .25:
                        continue
                    ok,pic = cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,73])
                    if not ok or pic.size>23000:
                        continue
                    try:
                        sock.sendto(HEADER.pack(b"JTF2",session.encode("ascii"),i,t,s,w)
                                    +pic.tobytes(),dest)
                    except OSError:
                        pass
        finally:
            self.active = False
