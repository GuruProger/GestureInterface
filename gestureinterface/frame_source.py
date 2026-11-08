"""Frame sources: live camera and static image sequences."""

from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np


class FrameSource(Protocol):
    """Anything that yields BGR frames until exhausted or closed."""

    def read(self) -> np.ndarray | None: ...

    def close(self) -> None: ...


class StaticImageSource:
    """Replays a fixed sequence of frames; returns ``None`` once exhausted."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self._index = 0

    def read(self) -> np.ndarray | None:
        if self._index >= len(self._frames):
            return None
        frame = self._frames[self._index]
        self._index += 1
        return frame

    def close(self) -> None:
        self._frames = []


def _open_capture(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(camera_index)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return capture


class CameraSource:
    """Live webcam frames via OpenCV."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480) -> None:
        self._capture = _open_capture(camera_index, width, height)
        if not self._capture.isOpened():
            self._capture.release()
            raise RuntimeError(f"Failed to open camera {camera_index} (is it connected?)")

    def read(self) -> np.ndarray | None:
        ok, frame = self._capture.read()
        return frame if ok else None

    def close(self) -> None:
        self._capture.release()
