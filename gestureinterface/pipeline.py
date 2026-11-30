"""Compose detection, gesture events and overlay drawing into one pipeline."""

from __future__ import annotations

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
    """Mirror, detect, classify events and draw the annotated frame."""

    def __init__(
        self,
        detector: HandDetector,
        engine: GestureEngine | None = None,
        swipes: SwipeDetector | None = None,
        swap_handedness: bool = True,
    ) -> None:
        self.detector = detector
        self.engine = engine if engine is not None else GestureEngine()
        self.swipes = swipes if swipes is not None else SwipeDetector()
        self.swap_handedness = swap_handedness
        self.last_event: GestureEvent | None = None
        self.last_hands: list[HandResult] = []

    def process(
        self, image: np.ndarray, timestamp_ms: int, fps: float | None = None
    ) -> tuple[np.ndarray, list[GestureEvent]]:
        """Process one BGR frame, returning the annotated frame and emitted events."""
        image = cv2.flip(image, 1)
        hands = self.detector.detect(image)
        if self.swap_handedness:
            hands = [replace(hand, handedness=flip_handedness(hand.handedness)) for hand in hands]
        self.last_hands = hands
        hand = hands[0] if hands else None

        events = self.engine.update(hand, timestamp_ms)

        palm = None
        if hand is not None and len(hand.landmarks) > _PALM_LANDMARK:
            landmark = hand.landmarks[_PALM_LANDMARK]
            palm = (landmark.x, landmark.y)
        if hand is not None:
            swipe_event = self.swipes.update(palm, timestamp_ms, hand.gesture)
        else:
            swipe_event = self.swipes.update(None, timestamp_ms)
        if swipe_event is not None:
            events.append(swipe_event)

        if events:
            self.last_event = events[-1]

        event_text = (
            f"{self.last_event.label} ({self.last_event.phase})" if self.last_event else None
        )
        draw_overlay(
            image,
            hands,
            fps=fps,
            gesture=self.engine.active,
            last_event=event_text,
        )
        return image, events
