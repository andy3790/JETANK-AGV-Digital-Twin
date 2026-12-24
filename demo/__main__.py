"""Run the offline PC player using python -m demo."""
import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description="JETANK 오프라인 PC 체험")
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("sample_data"),
                        help="합성 자료 폴더. 새 경로면 자동 생성")
    root = parser.parse_args().data.resolve()
    # The preview selects its scene at import time. Isolate it from legacy user settings.
    for key in list(os.environ):
        if key.startswith("JETANK_"):
            del os.environ[key]
    os.environ["JETANK_PREVIEW_DATA"] = str(root)
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog
        from PySide6.QtCore import QThread, Qt
        from .generate import generate
    except ImportError as error:
        raise SystemExit(f"{error}\nPC 환경을 설치한 뒤 demo/start_demo.cmd를 실행하세요.")
    app = QApplication([sys.argv[0]])
    if not root.exists():
        print("합성 예제를 생성하고 있습니다.", flush=True)
        class FirstRun(QThread):
            error = None

            def run(self):
                try:
                    generate(root)
                except Exception as exc:
                    self.error = str(exc) or type(exc).__name__

        wait = QProgressDialog("양방향 카메라 영상과 모의 주행 기록을 생성하고 있습니다.", None, 0, 0)
        wait.setWindowTitle("JETANK   |   첫 실행")
        wait.setWindowFlag(Qt.WindowCloseButtonHint, False)
        wait.setMinimumDuration(0)
        wait.setMinimumWidth(410)
        worker = FirstRun()
        worker.finished.connect(wait.accept)
        worker.start()
        wait.exec()
        worker.wait()
        if worker.error:
            QMessageBox.warning(None, "합성 자료 생성 실패", worker.error)
            return 1
    from .gui import Player
    window = Player(root)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
