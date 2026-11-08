"""Live demo: camera frames → hand landmarks → annotated window."""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from gestureinterface.detector import HandDetector, MPPipelineDetector
from gestureinterface.frame_source import CameraSource, FrameSource
from gestureinterface.model_download import DEFAULT_MODEL_PATH
from gestureinterface.overlay import draw_overlay


class FrameRate:
    """Rolling FPS estimator over a window of frame intervals."""

    def __init__(self, window_size: int = 30) -> None:
        self._intervals: deque[float] = deque(maxlen=window_size)
        self._last_ms: int | None = None

    def update(self, now_ms: int) -> float:
        if self._last_ms is not None:
            delta = now_ms - self._last_ms
            if delta > 0:
                self._intervals.append(float(delta))
        self._last_ms = now_ms
        return self.value

    @property
    def value(self) -> float:
        if not self._intervals:
            return 0.0
        mean_interval = sum(self._intervals) / len(self._intervals)
        return 1000.0 / mean_interval


def process_frame(image: np.ndarray, detector: HandDetector, fps: float | None) -> np.ndarray:
    """Mirror the frame for a selfie view, detect hands and draw the overlay."""
    image = cv2.flip(image, 1)
    hands = detector.detect(image)
    return draw_overlay(image, hands, fps)


def run(
    source: FrameSource,
    detector: HandDetector,
    display: bool = True,
    max_frames: int | None = None,
    window_name: str = "GestureInterface",
) -> int:
    """Process frames until the source is exhausted, ``q``/``ESC`` or ``max_frames``."""
    frame_rate = FrameRate()
    processed = 0

    try:
        while max_frames is None or processed < max_frames:
            frame = source.read()
            if frame is None:
                break

            processed += 1
            now_ms = int(time.perf_counter_ns() // 1_000_000)
            fps = frame_rate.update(now_ms)
            annotated = process_frame(frame, detector, fps)

            if display:
                cv2.imshow(window_name, annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        source.close()
        detector.close()
        if display:
            cv2.destroyAllWindows()

    if not display:
        print(f"Processed {processed} frames at {frame_rate.value:.1f} FPS")

    return processed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="GestureInterface live hand landmark demo")
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the hand_landmarker.task model",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after N frames (useful for smoke tests)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening a window",
    )
    args = parser.parse_args(argv)

    try:
        source = CameraSource(camera_index=args.camera_index)
        detector = MPPipelineDetector(model_path=args.model)
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    processed = run(
        source,
        detector,
        display=not args.no_display,
        max_frames=args.max_frames,
    )
    print(f"Processed {processed} frames")
