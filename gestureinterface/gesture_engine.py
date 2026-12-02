"""Temporal smoothing and hysteresis for static gesture labels."""

from __future__ import annotations

from collections import deque

from gestureinterface.events import GestureEvent
from gestureinterface.types import UNKNOWN_GESTURE, HandResult


class GestureEngine:
    """Confirm a stable static label over K frames and release it with hysteresis."""

    def __init__(
        self, confirm_frames: int = 5, release_frames: int = 5, min_confidence: float = 0.6
    ) -> None:
        self._confirm_frames = confirm_frames
        self._release_frames = release_frames
        self._min_confidence = min_confidence
        self._active = UNKNOWN_GESTURE
        self._active_score = 0.0
        self._candidate = UNKNOWN_GESTURE
        self._candidate_run = 0
        self._candidate_scores: deque[float] = deque(maxlen=max(confirm_frames, 1))
        self._missing_run = 0

    @property
    def active(self) -> str:
        """The currently stable gesture label (``unknown`` when none is active)."""
        return self._active

    def clone(self) -> GestureEngine:
        """Return a fresh engine with the same tuning and no active state."""
        return GestureEngine(
            confirm_frames=self._confirm_frames,
            release_frames=self._release_frames,
            min_confidence=self._min_confidence,
        )

    def update(self, hand: HandResult | None, timestamp_ms: int) -> list[GestureEvent]:
        """Feed one frame's hand and return any start/end events it causes."""
        if hand is not None and hand.gesture_score >= self._min_confidence:
            candidate = hand.gesture
            score = hand.gesture_score
        else:
            candidate = UNKNOWN_GESTURE
            score = 0.0

        if candidate == self._candidate:
            self._candidate_run += 1
        else:
            self._candidate = candidate
            self._candidate_run = 1
            self._candidate_scores.clear()
        self._candidate_scores.append(score)

        if self._active != UNKNOWN_GESTURE and candidate != self._active:
            self._missing_run += 1
        else:
            self._missing_run = 0

        events: list[GestureEvent] = []
        confirmed = candidate != UNKNOWN_GESTURE and self._candidate_run >= self._confirm_frames
        if confirmed:
            confidence = sum(self._candidate_scores) / len(self._candidate_scores)
            if candidate != self._active:
                if self._active != UNKNOWN_GESTURE:
                    events.append(
                        GestureEvent(self._active, self._active_score, timestamp_ms, "end")
                    )
                events.append(GestureEvent(candidate, confidence, timestamp_ms, "start"))
                self._active = candidate
                self._active_score = confidence
                self._missing_run = 0
        elif self._active != UNKNOWN_GESTURE and self._missing_run >= self._release_frames:
            events.append(GestureEvent(self._active, self._active_score, timestamp_ms, "end"))
            self._active = UNKNOWN_GESTURE
            self._active_score = 0.0
            self._missing_run = 0

        return events
