"""Position-indexed camera replay for the offline PC review."""
from bisect import bisect_right
from pickletools import genops
from PySide6.QtGui import QImage
from zipfile import BadZipFile, ZipFile
from .model import SCENE, SYNTHETIC

# Approximate frame indices where each coloured pad is visible, from two
# previously recorded front-camera laps. These do not inform the drive model.
CLIPS={
    "ccw":("e70c5bbb.clips",dict(home=120,orange=280,green=392,purple=454,blue=513,red=27)),
    "cw":("f28c3539.clips",dict(home=350,orange=221,green=120,purple=56,blue=6,red=439)),
}


def jpeg_frames(path):
    # Read the raw JPEG fields; no object deserialization.
    return [v for op,v,_ in genops(path.read_bytes())
            if op.name=="BINBYTES" and v.startswith(b"\xff\xd8")]


class Replay:
    def __init__(self):
        self.clips={}
        self.current=None
        self.image=QImage()
        self.fresh=False
        self.synthetic = SYNTHETIC
        if self.synthetic:
            return
        for direction,(name,_) in CLIPS.items():
            try:
                self.clips[direction]=jpeg_frames(SCENE.parent/name)
            except (OSError,ValueError):
                self.clips[direction]=[]

    def update(self,drive):
        if not drive.online:
            self.fresh=False
            return
        heading=drive.heading
        if self.synthetic:
            # Each camera sample has the same ordinal as a point on the clockwise path.
            sign = 1 if heading == "cw" else -1
            frame = (sign * drive.closest(drive.position)) % len(drive.track)
            key = heading, frame
            if key != self.current:
                try:
                    with ZipFile(SCENE.parent / ("synthetic-" + heading + ".zip")) as archive:
                        data = archive.read("frames/{:08d}.png".format(frame))
                    image = QImage.fromData(data, "PNG")
                except (KeyError, OSError, BadZipFile):
                    self.fresh = False
                    return
                if image.isNull():
                    self.fresh = False
                    return
                self.image, self.current = image, key
            self.fresh = True
            return
        frames=self.clips[heading]
        anchors=CLIPS[heading][1]
        if len(frames)<=max(anchors.values()):
            self.fresh=False
            return
        # Interpolate between landmarks, including the wrap at the end of each recording.
        sign=1 if heading=="cw" else -1
        n=len(drive.track)
        pos=(sign*drive.closest(drive.position))%n
        marks=sorted(((sign*i)%n,anchors[k]) for k,i in drive.stops.items())
        marks.append((marks[0][0]+n,marks[0][1]))
        if pos<marks[0][0]:
            pos+=n
        j=bisect_right([i for i,_ in marks],pos)
        a,start=marks[j-1]
        b,end=marks[j]
        frame=round(start+(pos-a)/(b-a)*((end-start)%len(frames)))%len(frames)
        key=heading,frame
        if key!=self.current:
            sample=QImage.fromData(frames[frame],"JPEG")
            if sample.isNull():
                self.fresh=False
                return
            self.image=sample
            self.current=key
        self.fresh=True
