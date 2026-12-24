"""Offline control regression with real Qt and the in-process video/FSM double."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import os
from .check_live import LivePanel, QApplication, check
from .check import Console, HistoryWorker, LocalHTTP, simulate, start_worker


def main():
    os.environ.update(QT_QPA_PLATFORM="offscreen", JETANK_TWIN="0")
    app = QApplication([])
    from agv_system.phase12.floor import cv2, np
    pic = np.full((224,224,3),192,np.uint8)
    pic[55:138,80:141] = (0,175,255)
    pic[:,103:114] = 15
    jpeg = cv2.imencode(".jpg", pic)[1].tobytes()
    shutdown, console = Event(), Console(max_pwm=1.)
    with TemporaryDirectory() as folder, LocalHTTP(console, 0) as http:
        root = Path(folder)
        history = HistoryWorker(console, root / "rpi", shutdown, create=True)
        workers = [start_worker(history.run), start_worker(http.serve_forever),
                   start_worker(simulate, console, history, root / "agv", shutdown, jpeg, Event(), True)]
        w = LivePanel(http.server_port,root)
        try:
            check(w,None)
        finally:
            w.shutdown()
            app.processEvents()
            shutdown.set()
            http.shutdown()
            for worker in workers:
                worker.join(3)


if __name__ == "__main__":
    main()
