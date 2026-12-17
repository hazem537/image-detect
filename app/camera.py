"""Camera enumeration and capture helpers."""

from __future__ import annotations

import os
import sys
from typing import Optional

import cv2

# Cut down OpenCV VIDEOIO spam on Windows while probing indexes
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass


def list_cameras(max_index: int = 4, skip_indexes: set[int] | None = None) -> list[tuple[int, str]]:
    """Probe camera indexes and return (index, label) for ones that open."""
    found: list[tuple[int, str]] = []
    misses = 0
    skip = skip_indexes or set()

    for idx in range(max_index):
        if idx in skip:
            found.append((idx, f"Camera {idx} (open in another view)"))
            misses = 0
            continue
        frame = _try_open_frame(idx)
        if frame is None:
            misses += 1
            if misses >= 2 and found:
                break
            continue
        misses = 0
        h, w = frame.shape[:2]
        found.append((idx, f"Camera {idx} ({w}x{h})"))
    return found


def _try_open_frame(index: int):
    # Prefer platform backend only while listing — avoids noisy fallback probes
    backend = _preferred_backend()
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    ok, frame = cap.read()
    cap.release()
    if ok and frame is not None:
        return frame
    return None


def _preferred_backend() -> int:
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_V4L2


class CameraStream:
    """Thin wrapper around cv2.VideoCapture with safe open/close."""

    def __init__(self) -> None:
        self._cap: Optional[cv2.VideoCapture] = None
        self.index: Optional[int] = None
        self.backend: Optional[int] = None
        self.path: Optional[str] = None
        self.kind: str = "camera"  # camera | video
        self.loop: bool = True

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def label(self) -> str:
        if self.kind == "video" and self.path:
            name = os.path.basename(self.path)
            return f"video {name}"
        if self.index is not None:
            return f"cam {self.index}"
        return "idle"

    def open(self, index: int, width: int = 1280, height: int = 720) -> bool:
        self.close()
        backends = [_preferred_backend(), cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                continue

            self._cap = cap
            self.index = index
            self.backend = backend
            self.path = None
            self.kind = "camera"
            return True
        return False

    def open_video(self, path: str, loop: bool = True) -> bool:
        self.close()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            return False
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._cap = cap
        self.path = path
        self.kind = "video"
        self.loop = loop
        self.index = None
        self.backend = None
        return True

    def read(self):
        if not self.is_open or self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        if ok and frame is not None:
            return True, frame
        if self.kind == "video" and self.loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return self._cap.read()
        return False, None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            self.index = None
            self.backend = None
            self.path = None
            self.kind = "camera"
