"""Video helpers (need OpenCV: pip install so101-labbench[video])."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def make_playable(path) -> bool:
    """OpenCV writes MPEG-4 Part 2 ('mp4v'), which browsers and QuickTime's preview do not play. Re-encode the file as
    H.264 in place when ffmpeg is installed; without ffmpeg the file is left as it is."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0 or shutil.which("ffmpeg") is None:
        return False
    tmp = path.with_name(path.stem + "_h264.mp4")
    try:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        "-movflags", "+faststart", str(tmp)], check=True, timeout=600)
        tmp.replace(path)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        return False


class Writer:
    """An MP4 of RGB frames, one write() per frame."""

    def __init__(self, path, fps):
        self.path, self.fps, self._w = Path(path), float(fps), None

    def write(self, rgb):
        import cv2
        if self._w is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._w = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (rgb.shape[1], rgb.shape[0]))
        self._w.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        if self._w is not None:
            self._w.release()
            self._w = None
            make_playable(self.path)
        return str(self.path)
