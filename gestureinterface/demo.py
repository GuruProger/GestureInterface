"""Live demo: camera frames → gesture events → annotated window."""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from gestureinterface.detector import HandDetector, MPGestureDetector
from gestureinterface.frame_source import CameraSource, FrameSource
from gestureinterface.model_download import DEFAULT_GESTURE_MODEL_PATH
from gestureinterface.pipeline import GesturePipeline
from gestureinterface.recording import EventRecorder
from gestureinterface.swipe import SwipeDetector, SwipeDiagnostics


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
    """Convenience wrapper that classifies a single frame through a fresh pipeline."""
    pipeline = GesturePipeline(detector)
    annotated, _ = pipeline.process(image, timestamp_ms=0, fps=fps)
    return annotated


def format_swipe_diagnostics(diagnostics: SwipeDiagnostics, *, hand: str | None = None) -> str:
    """Render one diagnostics snapshot; ``rejected=fired`` carries the emitted label."""
    reason = "fired" if diagnostics.rejected is None else diagnostics.rejected
    direction = diagnostics.label or "none"
    text = (
        f"swipe-debug: dir={direction} "
        f"dx={diagnostics.dx:+.3f} dy={diagnostics.dy:+.3f} "
        f"dist={diagnostics.distance:.3f} "
        f"path={diagnostics.path_length:.3f} "
        f"straight={diagnostics.straightness:.3f} "
        f"speed={diagnostics.speed:.2f} tail={diagnostics.tail_speed:.2f} "
        f"span={diagnostics.span_ms} samples={diagnostics.samples} "
        f"start=({diagnostics.start[0]:.2f},{diagnostics.start[1]:.2f}) "
        f"end=({diagnostics.end[0]:.2f},{diagnostics.end[1]:.2f}) "
        f"rejected={reason} t={diagnostics.timestamp_ms} "
        f"pose={diagnostics.pose or 'none'}"
    )
    if hand is not None:
        text += f" hand={hand}"
    return text


def run(
    source: FrameSource,
    detector: HandDetector,
    display: bool = True,
    max_frames: int | None = None,
    window_name: str = "GestureInterface",
    *,
    swipes: SwipeDetector | None = None,
    swipe_debug: bool = False,
    swap_handedness: bool = True,
    events_out: Path | None = None,
    session_id: str | None = None,
) -> int:
    """Process frames until the source is exhausted, ``q``/``ESC`` or ``max_frames``."""
    frame_rate = FrameRate()
    processed = 0
    pipeline = GesturePipeline(detector, swipes=swipes, swap_handedness=swap_handedness)
    last_diagnostics: dict[str, SwipeDiagnostics | None] = {}
    last_present: dict[str, bool | None] = {}
    recorder: EventRecorder | None = None

    try:
        if events_out is not None:
            recorder = EventRecorder(events_out, session_id=session_id)
            print(f"events: writing to {recorder.path} session={recorder.session_id}")

        while max_frames is None or processed < max_frames:
            frame = source.read()
            if frame is None:
                break

            processed += 1
            now_ms = int(time.perf_counter_ns() // 1_000_000)
            fps = frame_rate.update(now_ms)
            annotated, events = pipeline.process(frame, now_ms, fps)

            # Always log events to stdout: the on-screen overlay is unreadable while
            # copying behaviour from a live run, and direction is the whole point.
            for event in events:
                hand = f" hand={event.handedness}" if event.handedness is not None else ""
                print(
                    f"event: {event.label} ({event.phase}, {event.confidence:.2f}){hand} "
                    f"t={event.timestamp_ms}"
                )
                if recorder is not None:
                    recorder.write(event)

            if swipe_debug:
                for key, swipe in pipeline.swipes.items():
                    present = swipe.hand_present
                    if present != last_present.get(key) and last_present.get(key) is not None:
                        state = "found" if present else "lost"
                        print(f"swipe-debug: hand-{state} t={now_ms} hand={key}")
                    last_present[key] = present

                    diagnostics = swipe.last_diagnostics
                    if diagnostics is None:
                        last_diagnostics[key] = None
                    elif diagnostics != last_diagnostics.get(key):
                        print(format_swipe_diagnostics(diagnostics, hand=key))
                        last_diagnostics[key] = diagnostics

            if display:
                cv2.imshow(window_name, annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        if recorder is not None:
            recorder.close()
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
        default=DEFAULT_GESTURE_MODEL_PATH,
        help="Path to the gesture_recognizer.task model",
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
    parser.add_argument(
        "--swipe-min-distance",
        type=float,
        default=None,
        help="Override the swipe detector's minimum net palm displacement",
    )
    parser.add_argument(
        "--swipe-debug",
        action="store_true",
        help="Print per-frame swipe diagnostics",
    )
    parser.add_argument(
        "--swap-handedness",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Swap MediaPipe Left/Right handedness to compensate for the selfie mirror "
            "(default: enabled)"
        ),
    )
    parser.add_argument(
        "--max-hands",
        type=int,
        default=2,
        help="Maximum number of hands to detect (default: 2)",
    )
    parser.add_argument(
        "--events-out",
        type=Path,
        default=None,
        help="Write gesture events as JSONL to this file",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Session id for --events-out (default: generated)",
    )
    args = parser.parse_args(argv)

    detector: MPGestureDetector | None = None
    try:
        # Open the detector first: a missing model must not leave the camera held.
        detector = MPGestureDetector(model_path=args.model, num_hands=args.max_hands)
        source = CameraSource(camera_index=args.camera_index)
    except RuntimeError as error:
        if detector is not None:
            detector.close()
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    print(
        f"camera: index={args.camera_index} backend={source.backend_name} "
        f"{source.width}x{source.height}@{source.fps}"
    )
    if "FFMPEG" in source.backend_name.upper():
        print(
            "warning: camera fell back to the FFMPEG backend, which buffers frames "
            "and adds noticeable latency; the V4L2 device is busy or missing. Try another "
            "index: on laptops the capture node is usually 0 and the extra /dev/videoN "
            "nodes are metadata",
            file=sys.stderr,
        )

    swipes = (
        SwipeDetector(min_distance=args.swipe_min_distance)
        if args.swipe_min_distance is not None
        else None
    )

    assert detector is not None  # the except branch exits on failure

    processed = run(
        source,
        detector,
        display=not args.no_display,
        max_frames=args.max_frames,
        swipes=swipes,
        swipe_debug=args.swipe_debug,
        swap_handedness=args.swap_handedness,
        events_out=args.events_out,
        session_id=args.session_id,
    )
    print(f"Processed {processed} frames")
