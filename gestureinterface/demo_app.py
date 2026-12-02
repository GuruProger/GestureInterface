"""Gesture-controlled slide demo: live camera and generated slides side by side."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from gestureinterface.demo import FrameRate
from gestureinterface.detector import HandDetector, MPGestureDetector
from gestureinterface.frame_source import CameraSource, FrameSource
from gestureinterface.model_download import DEFAULT_GESTURE_MODEL_PATH
from gestureinterface.pipeline import GesturePipeline
from gestureinterface.recording import EventRecorder
from gestureinterface.slides import SlideDeck

WINDOW_NAME = "GestureInterface Demo"
_PALM_LANDMARK = 9


def compose_view(video: np.ndarray, panel: np.ndarray) -> np.ndarray:
    """Stack two BGR frames horizontally, keeping their shared height."""
    if video.ndim != 3 or video.shape[2] != 3:
        raise ValueError("video must be a 3-channel BGR frame")
    if panel.ndim != 3 or panel.shape[2] != 3:
        raise ValueError("panel must be a 3-channel BGR frame")
    if video.shape[0] != panel.shape[0]:
        raise ValueError("video and panel must have the same height")
    return np.hstack((video, panel))


def run(
    source: FrameSource,
    detector: HandDetector,
    display: bool = True,
    max_frames: int | None = None,
    window_name: str = WINDOW_NAME,
    *,
    deck: SlideDeck | None = None,
    swap_handedness: bool = True,
    events_out: Path | None = None,
    session_id: str | None = None,
    control_hand: str = "right",
) -> int:
    """Process frames until the source is exhausted, ``q``/``ESC`` or ``max_frames``."""
    deck = deck if deck is not None else SlideDeck()
    frame_rate = FrameRate()
    processed = 0
    pipeline = GesturePipeline(detector, swap_handedness=swap_handedness)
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

            for event in events:
                hand = f" hand={event.handedness}" if event.handedness is not None else ""
                print(
                    f"event: {event.label} ({event.phase}, {event.confidence:.2f}){hand} "
                    f"t={event.timestamp_ms}"
                )
                if recorder is not None:
                    recorder.write(event)

            control_events = [
                event
                for event in events
                if control_hand == "both" or (event.handedness or "").lower() == control_hand
            ]
            changed = deck.handle_events(control_events)
            if deck.tick(now_ms):
                changed = True
            if changed:
                print(f"demo: slide {deck.index + 1}/{deck.count} zoom={deck.mode}")

            if deck.mode == "magnify" and pipeline.last_hands:
                hand = None
                if control_hand != "both":
                    hand = next(
                        (
                            candidate
                            for candidate in pipeline.last_hands
                            if (candidate.handedness or "").lower() == control_hand
                        ),
                        None,
                    )
                if hand is None:
                    hand = pipeline.last_hands[0]
                if len(hand.landmarks) > _PALM_LANDMARK:
                    palm = hand.landmarks[_PALM_LANDMARK]
                    deck.update_pointer(palm.x, palm.y)

            panel = deck.render(annotated.shape[1], annotated.shape[0])
            view = compose_view(annotated, panel)
            if display:
                cv2.imshow(window_name, view)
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
    parser = argparse.ArgumentParser(description="Gesture-controlled slide demo")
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
        "--window-name",
        default=WINDOW_NAME,
        help="OpenCV window title",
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
        "--control-hand",
        choices=("left", "right", "both"),
        default="right",
        help="Hand whose events drive the slide deck (default: right)",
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

    assert detector is not None  # the except branch exits on failure

    deck = SlideDeck()
    print(
        f"demo: {deck.count} slides; swipe left/right to navigate, "
        "fist=zoom, iloveyou=lock, palm=reset"
    )

    processed = run(
        source,
        detector,
        display=not args.no_display,
        max_frames=args.max_frames,
        window_name=args.window_name,
        deck=deck,
        swap_handedness=args.swap_handedness,
        events_out=args.events_out,
        session_id=args.session_id,
        control_hand=args.control_hand,
    )
    print(f"Processed {processed} frames")


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    main()
