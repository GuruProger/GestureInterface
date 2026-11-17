"""Rule-based swipe detection over the recent palm trajectory."""

from __future__ import annotations

import math

from gestureinterface.events import GestureEvent

Sample = tuple[int, float, float]

_MIN_AXIS_RATIO = 1.5


class SwipeDetector:
    """Emit one ``instant`` event when the palm moves far and fast enough."""

    def __init__(
        self,
        min_distance: float = 0.18,
        max_window_ms: int = 400,
        min_span_ms: int = 80,
        min_samples: int = 3,
        cooldown_ms: int = 600,
    ) -> None:
        self._min_distance = min_distance
        self._max_window_ms = max_window_ms
        self._min_span_ms = min_span_ms
        self._min_samples = min_samples
        self._cooldown_ms = cooldown_ms
        self._samples: list[Sample] = []
        self._last_timestamp_ms: int | None = None
        self._last_fire_ms: int | None = None

    def reset(self) -> None:
        """Clear the trajectory buffer, timestamp history and cooldown."""
        self._samples.clear()
        self._last_timestamp_ms = None
        self._last_fire_ms = None

    def update(self, palm: tuple[float, float] | None, timestamp_ms: int) -> GestureEvent | None:
        """Feed a normalized palm position and return a swipe event when one completes."""
        if palm is None:
            self._samples.clear()
            return None

        if self._last_timestamp_ms is not None and timestamp_ms < self._last_timestamp_ms:
            self._samples.clear()
        self._last_timestamp_ms = timestamp_ms

        if self._last_fire_ms is not None and timestamp_ms - self._last_fire_ms < self._cooldown_ms:
            self._samples.clear()
            return None

        self._samples.append((timestamp_ms, palm[0], palm[1]))
        cutoff = timestamp_ms - self._max_window_ms
        self._samples = [sample for sample in self._samples if sample[0] >= cutoff]

        if len(self._samples) < self._min_samples:
            return None

        start_time, start_x, start_y = self._samples[0]
        if timestamp_ms - start_time < self._min_span_ms:
            return None

        dx = palm[0] - start_x
        dy = palm[1] - start_y
        distance = math.hypot(dx, dy)
        if distance <= self._min_distance:
            return None

        abs_x, abs_y = abs(dx), abs(dy)
        if abs_x >= abs_y:
            if abs_y > 0 and abs_x / abs_y < _MIN_AXIS_RATIO:
                return None
            label = "swipe_right" if dx > 0 else "swipe_left"
        else:
            if abs_x > 0 and abs_y / abs_x < _MIN_AXIS_RATIO:
                return None
            label = "swipe_down" if dy > 0 else "swipe_up"

        self._samples.clear()
        self._last_fire_ms = timestamp_ms
        confidence = min(1.0, distance / (2 * self._min_distance))
        return GestureEvent(label, confidence, timestamp_ms, "instant")
