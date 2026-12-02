"""Small in-process SDK for embedding gesture recognition and event sinks."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from gestureinterface.contracts import SessionContext, WireEvent, encode_event
from gestureinterface.events import GestureEvent

if TYPE_CHECKING:
    from gestureinterface.detector import HandDetector
    from gestureinterface.frame_source import FrameSource
    from gestureinterface.pipeline import GesturePipeline
    from gestureinterface.swipe import SwipeDetector


class EventSink(Protocol):
    """Receives validated wire events from a ``GestureSession``."""

    def emit(self, event: WireEvent) -> None: ...

    def close(self) -> None: ...


class JsonlSink:
    """Append wire events to a UTF-8 JSONL file."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8", buffering=1)

    def emit(self, event: WireEvent) -> None:
        self._handle.write(encode_event(event) + "\n")

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()


class CallbackSink:
    """Forward each wire event to a Python callback."""

    def __init__(self, callback: Callable[[WireEvent], None]) -> None:
        self._callback = callback

    def emit(self, event: WireEvent) -> None:
        self._callback(event)

    def close(self) -> None:
        """No resources to release."""


class MultiSink:
    """Fan one event out to several sinks in order."""

    def __init__(self, sinks: Iterable[EventSink]) -> None:
        self._sinks = list(sinks)

    def emit(self, event: WireEvent) -> None:
        for sink in self._sinks:
            sink.emit(event)

    def close(self) -> None:
        for sink in self._sinks:
            sink.close()


class GestureSession:
    """Own a pipeline, a session id and the sinks that receive each event.

    Use ``process`` for embedding in an existing frame loop, or ``run`` for the
    camera loop used by the demo applications.
    """

    def __init__(
        self,
        *,
        source: FrameSource | None = None,
        detector: HandDetector | None = None,
        camera_index: int = 0,
        model_path: str | Path | None = None,
        sinks: Iterable[EventSink] = (),
        session_id: str | None = None,
        swap_handedness: bool = True,
        swipes: SwipeDetector | None = None,
        num_hands: int = 2,
    ) -> None:
        self._source = source
        self._detector = detector
        self._camera_index = camera_index
        self._model_path = model_path
        self._sinks = list(sinks)
        self._context = SessionContext(session_id)
        self._swap_handedness = swap_handedness
        self._swipes = swipes
        self._num_hands = num_hands
        self._pipeline: GesturePipeline | None = None
        self._closed = False

    @property
    def session_id(self) -> str:
        """Stable id attached to every emitted wire event."""
        return self._context.session_id

    def _ensure_pipeline(self) -> GesturePipeline:
        if self._closed:
            raise RuntimeError("gesture session is closed")
        if self._pipeline is None:
            if self._detector is None:
                from gestureinterface.detector import MPGestureDetector

                if self._model_path is None:
                    self._detector = MPGestureDetector(num_hands=self._num_hands)
                else:
                    self._detector = MPGestureDetector(
                        Path(self._model_path), num_hands=self._num_hands
                    )
            from gestureinterface.pipeline import GesturePipeline as Pipeline

            self._pipeline = Pipeline(
                self._detector,
                swipes=self._swipes,
                swap_handedness=self._swap_handedness,
            )
        return self._pipeline

    def process(
        self,
        frame: np.ndarray,
        timestamp_ms: int,
        fps: float | None = None,
    ) -> list[GestureEvent]:
        """Process one BGR frame and emit each event to every sink.

        The returned ``GestureEvent`` objects are the pipeline's raw events; the
        sinks receive equivalent ``WireEvent`` objects with ids and sequences.
        """
        pipeline = self._ensure_pipeline()
        _, events = pipeline.process(frame, timestamp_ms, fps)
        for event in events:
            wire = self._context.wrap(event)
            for sink in self._sinks:
                sink.emit(wire)
        return events

    def run(
        self,
        max_frames: int | None = None,
        display: bool = False,
        window_name: str = "GestureInterface SDK",
    ) -> int:
        """Read frames until exhaustion, ``q``/``ESC`` or ``max_frames``."""
        if self._closed:
            raise RuntimeError("gesture session is closed")
        if self._source is None:
            from gestureinterface.frame_source import CameraSource

            self._source = CameraSource(camera_index=self._camera_index)

        processed = 0
        try:
            while max_frames is None or processed < max_frames:
                frame = self._source.read()
                if frame is None:
                    break
                processed += 1
                now_ms = int(time.perf_counter_ns() // 1_000_000)
                annotated, events = self._ensure_pipeline().process(frame, now_ms)
                for event in events:
                    wire = self._context.wrap(event)
                    for sink in self._sinks:
                        sink.emit(wire)
                if display:
                    cv2.imshow(window_name, annotated)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
        finally:
            self.close()
            if display:
                cv2.destroyAllWindows()
        return processed

    def close(self) -> None:
        """Close sinks and owned capture/detector resources; idempotent."""
        if self._closed:
            return
        self._closed = True
        try:
            for sink in self._sinks:
                sink.close()
        finally:
            try:
                if self._source is not None:
                    self._source.close()
            finally:
                if self._detector is not None:
                    self._detector.close()
                self._pipeline = None

    def __enter__(self) -> GestureSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "CallbackSink",
    "EventSink",
    "GestureSession",
    "JsonlSink",
    "MultiSink",
]
