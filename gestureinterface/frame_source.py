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


def _open_capture(camera_index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    """Open ``camera_index`` with the settings that keep capture latency low.

    The V4L2 backend is requested explicitly on the first attempt: without it
    OpenCV can silently fall back to its FFMPEG backend, which buffers frames
    and makes a single webcam feel half a second behind. The plain
    two-argument constructor is the fallback for hosts without V4L2.

    MJPG is forced because uncompressed frames exceed USB bandwidth and the
    driver then throttles the stream. ``CAP_PROP_BUFFERSIZE`` is deliberately
    left alone: on the V4L2/OpenCV stack used here, asking for a one-frame
    buffer renegotiates the stream to 8 fps (120 ms per frame) instead of the
    16-30 fps it delivers with the driver default. ``set()`` returns ``False``
    on drivers that reject a property, so the return values are deliberately
    ignored: the stream is still usable.
    """
    capture = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(camera_index)

    if capture.isOpened():
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FPS, fps)
    return capture


def _read_int(capture: cv2.VideoCapture, prop: int, default: int) -> int:
    """Read an integer property, falling back to ``default`` when the backend refuses."""
    try:
        value = int(round(capture.get(prop)))
    except Exception:  # pragma: no cover - defensive against backend quirks
        return default
    return value if value > 0 else default


def _backend_name(capture: cv2.VideoCapture) -> str:
    """Best-effort backend label; exotic captures degrade to ``"unknown"``."""
    get_name = getattr(capture, "getBackendName", None)
    if get_name is None:
        return "unknown"
    try:
        name = get_name()
    except Exception:  # pragma: no cover - defensive against backend quirks
        return "unknown"
    return name or "unknown"


class CameraSource:
    """Live webcam frames via OpenCV."""

    def __init__(
        self, camera_index: int = 0, width: int = 640, height: int = 480, fps: int = 30
    ) -> None:
        self._capture = _open_capture(camera_index, width, height, fps)
        if not self._capture.isOpened():
            self._capture.release()
            raise RuntimeError(f"Failed to open camera {camera_index} (is it connected?)")
        self.backend_name: str = _backend_name(self._capture)
        # Read back what the driver actually granted; ``set()`` is advisory.
        self.width: int = _read_int(self._capture, cv2.CAP_PROP_FRAME_WIDTH, width)
        self.height: int = _read_int(self._capture, cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.fps: int = _read_int(self._capture, cv2.CAP_PROP_FPS, fps)

    def read(self) -> np.ndarray | None:
        ok, frame = self._capture.read()
        return frame if ok else None

    def close(self) -> None:
        self._capture.release()
