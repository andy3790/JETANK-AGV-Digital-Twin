import os
import signal
import sys

from PySide6.QtWidgets import QApplication


def main():
    app = QApplication(sys.argv)
    modern = os.getenv("JETANK_UI2", "1") == "1"
    if modern:
        from .live import LivePanel as Panel
    else:
        from .window import Panel
    window = Panel(int(os.environ.get("JETANK_PORT", "8074")))
    signal.signal(signal.SIGTERM, lambda *_: window.shutdown() if modern else window.close())
    window.showFullScreen()
    if not modern and os.environ.get("JETANK_DESTINATION") == "1":
        window.tab(2)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
