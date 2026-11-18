"""Frame sources: a video file or a folder of images named <sec>-<nsec>.jpg."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

_STAMPED = re.compile(r"^(\d+)-(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)


def stamped_images(folder: str | Path) -> list[tuple[int, Path]]:
    """(epoch ns, path) of every <sec>-<nsec> image in folder, oldest first; other files ignored."""
    stamped = []
    for p in Path(folder).iterdir():
        m = _STAMPED.match(p.name)
        if m:
            stamped.append((int(m.group(1)) * 1_000_000_000 + int(m.group(2)), p))
    if not stamped:
        raise FileNotFoundError(f"no <sec>-<nsec> images in {folder}")
    return sorted(stamped)


class FrameSource:
    """Yields (t, BGR frame) with t in seconds from the first frame."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if self.path.is_dir():
            stamped = stamped_images(self.path)
            self._files = [p for _, p in stamped]
            epoch = np.array([ns for ns, _ in stamped]) * 1e-9
            self.t0_epoch: float | None = float(epoch[0])
            self._t = epoch - epoch[0]
        else:
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                raise FileNotFoundError(f"cannot open video {self.path}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            self._files = None
            self.t0_epoch = None
            self._t = np.arange(n) / fps

    def __len__(self) -> int:
        return len(self._t)

    def timestamps(self) -> np.ndarray:
        return self._t.copy()

    def nearest(self, t: float) -> tuple[float, np.ndarray]:
        """Frame whose timestamp is closest to t (seconds from the first frame)."""
        i = int(np.abs(self._t - t).argmin())
        if self._files is not None:
            img = cv2.imread(str(self._files[i]))
        else:
            cap = cv2.VideoCapture(str(self.path))
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            img = cap.read()[1]
            cap.release()
        if img is None:
            raise OSError(f"cannot read frame {i} of {self.path}")
        return float(self._t[i]), img

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        if self._files is not None:
            for t, p in zip(self._t, self._files):
                img = cv2.imread(str(p))
                if img is None:
                    raise OSError(f"cannot read image {p}")
                yield float(t), img
            return
        cap = cv2.VideoCapture(str(self.path))
        try:
            for t in self._t:
                ok, img = cap.read()
                if not ok:
                    break
                yield float(t), img
        finally:
            cap.release()
