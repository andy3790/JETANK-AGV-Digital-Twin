"""Add the shared calibrated road controller to the existing Python 3.6-compatible field archive."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

SOURCE = Path(__file__).resolve().parents[1]/"mobilenetv2_tools/jetank_ml"


def build(archive):
    files = {"jetank_road_policy/"+n:(SOURCE/n).read_bytes() for n in ("camera.py","centered.py","taught_curve.py")}
    tmp = archive.with_suffix(".centered.tmp")
    with ZipFile(archive) as old, ZipFile(tmp,"w",compression=ZIP_DEFLATED) as new:
        for item in old.infolist():
            if item.filename not in files:
                new.writestr(item,old.read(item.filename))
        for name,data in files.items():
            new.writestr(name,data)
    with ZipFile(tmp) as check:
        if check.testzip() is not None:
            raise ValueError("Invalid policy package")
    tmp.replace(archive)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    build(p.parse_args().archive)
