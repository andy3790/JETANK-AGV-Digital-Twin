"""Read-only Tk preview for a trusted 3B stream. No recording or control."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk

from PIL import ImageTk

from . import DisplayTracker, VideoReceiver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("port", type=int)
    parser.add_argument("boot_id")
    args = parser.parse_args()

    root = tk.Tk()
    root.title("JETANK")
    canvas = tk.Label(root)
    canvas.pack()
    status = tk.Label(root, text="영상 대기 중")
    status.pack()
    tracker = DisplayTracker(args.boot_id)
    receiver = VideoReceiver((args.host, args.port))

    def pull_image():
        frame = receiver.pull()
        return (frame, frame.decode_rgb()) if frame else (None, None)

    pending = None
    with ThreadPoolExecutor(max_workers=1) as worker:
        def refresh():
            nonlocal pending
            if pending is not None and pending.done():
                try:
                    frame, image = pending.result()
                except (OSError, EOFError, ValueError):
                    frame = None
                pending = None
                if frame is not None and canvas.winfo_viewable() and tracker.receive(frame):
                    photo = ImageTk.PhotoImage(image)
                    canvas.configure(image=photo)
                    canvas.image = photo
                    canvas.update_idletasks()
                    tracker.mark_displayed(frame)
            current = tracker.view_frame_id(args.boot_id)
            status.configure(text=f"표시 프레임 {current}" if current is not None else "새 영상 미확인")
            if pending is None:
                pending = worker.submit(pull_image)
            root.after(25, refresh)

        root.after(25, refresh)
        root.mainloop()


if __name__ == "__main__":
    main()
