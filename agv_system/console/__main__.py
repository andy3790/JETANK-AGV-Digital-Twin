"""Run the RPi-local operator UI or the offline synthetic rehearsal."""
import argparse
import signal
from pathlib import Path
from threading import Event
from time import sleep

from agv_system.video import VideoReceiver
from agv_system.video.stream import CameraStream

from . import Console, Roles
from .http import LocalHTTP
from .runtime import HistoryWorker, mqtt_loop, start_worker, video_loop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--mqtt", action="store_true", help="use the local plain MQTT demo broker")
    parser.add_argument("--port", type=int, default=8074)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--init-store", action="store_true", help="initialize a new RPi spool")
    parser.add_argument("--broker-host", default="127.0.0.1")
    parser.add_argument("--broker-port", type=int, default=1883)
    parser.add_argument("--video", metavar="IP:PORT")
    parser.add_argument("--stream-video", action="store_true", help="persistent 9B Jetson viewer")
    parser.add_argument("--firestore", action="store_true", help="sync RPi history to the team project")
    parser.add_argument("--max-pwm", type=float)
    parser.add_argument("--allow-unlock", action="store_true")
    args = parser.parse_args()
    if not all(1 <= p <= 65535 for p in (args.broker_port, args.port)):
        parser.error("invalid broker or panel port")
    if args.mqtt and not args.video:
        parser.error("--mqtt requires --video")
    if args.demo and args.firestore:
        parser.error("synthetic runs cannot publish to Firestore")

    roles = Roles(unlock=args.demo or args.allow_unlock)
    source = "합성 영상 · 모터 대역" if args.demo else "RPi 로컬 · AGV_01"
    console = Console(roles=roles, source=source, max_pwm=.25 if args.demo else args.max_pwm)
    shutdown = Event()
    rpi = args.store / "rpi"
    sync = None
    if args.firestore:
        from agv_system.storage.sync import CloudSync
        sync = CloudSync()
    history = HistoryWorker(console, rpi, shutdown,
                            sync=sync,
                            create=args.init_store or args.demo and not rpi.exists())
    with LocalHTTP(console, args.port) as http:
        if args.demo:
            from .demo import run_demo
            workers = [start_worker(run_demo, console, history, args.store / "agv", shutdown)]
        else:
            host, port = args.video.rsplit(":", 1)
            receiver = (CameraStream if args.stream_video else VideoReceiver)((host, int(port)))
            workers = [start_worker(mqtt_loop, console, history, shutdown, host=args.broker_host,
                                    port=args.broker_port),
                       start_worker(video_loop, console, receiver, shutdown)]
        if sync:
            workers.append(start_worker(sync.run, shutdown))
        workers.append(start_worker(history.run))
        print(http.url, flush=True)
        if args.mqtt and args.stream_video:
            # The Pi launcher uses TERM for its background service.
            signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            console.close_screens()
            sleep(.1)  # Give the control link a turn to send the normal close STOP.
            shutdown.set()
            for worker in workers:
                worker.join(5)
            if args.mqtt and args.stream_video:
                receiver.close()


if __name__ == "__main__":
    main()
