"""Compose detection, gesture events and overlay drawing into one pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import cv2
import numpy as np

from gestureinterface.detector import HandDetector
from gestureinterface.events import GestureEvent
from gestureinterface.gesture_engine import GestureEngine
from gestureinterface.overlay import draw_overlay
from gestureinterface.swipe import SwipeDetector
from gestureinterface.types import HandResult
from gestureinterface.types import swap_handedness as flip_handedness

_PALM_LANDMARK = 9


class GesturePipeline:
    """Mirror, detect, classify events per hand and draw the annotated frame."""

    def __init__(
        self,
        detector: HandDetector,
        engine: GestureEngine | None = None,
        swipes: SwipeDetector | None = None,
        swap_handedness: bool = True,
        *,
        engines: Mapping[str, GestureEngine] | None = None,
        swipe_detectors: Mapping[str, SwipeDetector] | None = None,
    ) -> None:
        self.detector = detector
        self.engines: dict[str, GestureEngine] = dict(engines or {})
        self.swipes: dict[str, SwipeDetector] = dict(swipe_detectors or {})
        # Each hand gets its own state; seed instances provide the tuning for every
        # hand, but only the first hand uses the seed object itself.
        self._engine_template = engine
        self._swipe_template = swipes
        self.swap_handedness = swap_handedness
        self.last_event: GestureEvent | None = None
        self.last_hands: list[HandResult] = []

    def _ensure_slots(self, key: str) -> None:
        """Create independent engine and swipe state for ``key`` on first sight."""
        if key not in self.engines:
            if self._engine_template is not None:
                self.engines[key] = self._engine_template
                self._engine_template = self._engine_template.clone()
            else:
                self.engines[key] = GestureEngine()
        if key not in self.swipes:
            if self._swipe_template is not None:
                self.swipes[key] = self._swipe_template
                self._swipe_template = self._swipe_template.clone()
            else:
                self.swipes[key] = SwipeDetector()

    @staticmethod
    def _base_label(key: str) -> str:
        return key.split("#", 1)[0]

    def process(
        self, image: np.ndarray, timestamp_ms: int, fps: float | None = None
    ) -> tuple[np.ndarray, list[GestureEvent]]:
        """Process one BGR frame, returning the annotated frame and emitted events."""
        image = cv2.flip(image, 1)
        hands = self.detector.detect(image)
        if self.swap_handedness:
            hands = [replace(hand, handedness=flip_handedness(hand.handedness)) for hand in hands]
        self.last_hands = hands

        present: dict[str, HandResult] = {}
        used: set[str] = set()
        for hand in hands:
            base = (hand.handedness or "unknown").lower()
            key = base
            suffix = 2
            while key in used:
                key = f"{base}#{suffix}"
                suffix += 1
            used.add(key)
            present[key] = hand

        events: list[GestureEvent] = []
        for key, hand in present.items():
            self._ensure_slots(key)
            base = self._base_label(key)
            for event in self.engines[key].update(hand, timestamp_ms):
                events.append(replace(event, handedness=base))

            palm = None
            if len(hand.landmarks) > _PALM_LANDMARK:
                landmark = hand.landmarks[_PALM_LANDMARK]
                palm = (landmark.x, landmark.y)
            swipe_event = self.swipes[key].update(palm, timestamp_ms, hand.gesture)
            if swipe_event is not None:
                events.append(replace(swipe_event, handedness=base))

        for key in list(dict.fromkeys([*self.engines, *self.swipes])):
            if key in present:
                continue
            base = self._base_label(key)
            self._ensure_slots(key)
            for event in self.engines[key].update(None, timestamp_ms):
                events.append(replace(event, handedness=base))
            swipe_event = self.swipes[key].update(None, timestamp_ms)
            if swipe_event is not None:
                events.append(replace(swipe_event, handedness=base))

        if events:
            self.last_event = events[-1]

        if self.last_event is not None and self.last_event.handedness:
            event_text = (
                f"{self.last_event.handedness} {self.last_event.label} ({self.last_event.phase})"
            )
        elif self.last_event is not None:
            event_text = f"{self.last_event.label} ({self.last_event.phase})"
        else:
            event_text = None

        active = {
            key: engine.active for key, engine in self.engines.items() if engine.active != "unknown"
        }
        draw_overlay(
            image,
            hands,
            fps=fps,
            gesture=active or None,
            last_event=event_text,
        )
        return image, events
