from PySide6.QtWidgets import QApplication
from .console import Console
from .model import SCENE

def main():
    if not SCENE.is_file():
        raise SystemExit("python -m demo.generate 로 합성 자료를 만들거나 "
                         "JETANK_PREVIEW_DATA에 기존 지도 폴더를 지정하세요.")
    app=QApplication([])
    panel=Console()
    panel.show()
    panel.raise_()
    panel.activateWindow()
    return app.exec()


if __name__=="__main__":
    raise SystemExit(main())
