"""Hand landmark data types and conversion from MediaPipe task results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Landmark:
    """A single normalized hand landmark (MediaPipe convention: x, y in [0, 1])."""

    x: float
    y: float
    z: float

    def to_pixels(self, width: int, height: int) -> tuple[int, int]:
        """Convert normalized coordinates to clamped pixel coordinates."""
        px = min(max(int(self.x * width), 0), width - 1)
        py = min(max(int(self.y * height), 0), height - 1)
        return px, py


@dataclass(slots=True)
class HandResult:
    """One detected hand with its landmarks."""

    landmarks: list[Landmark]
    handedness: str
    timestamp_ms: int


def hands_from_mediapipe(raw: Any, timestamp_ms: int) -> list[HandResult]:
    """Convert a MediaPipe HandLandmarkerResult into plain :class:`HandResult` objects."""
    hands: list[HandResult] = []
    hand_landmarks = getattr(raw, "hand_landmarks", [])
    handedness = getattr(raw, "handedness", [])

    for index, landmarks in enumerate(hand_landmarks):
        converted = [Landmark(float(lm.x), float(lm.y), float(lm.z)) for lm in landmarks]
        categories = handedness[index] if index < len(handedness) else []
        label = categories[0].category_name if categories else "Unknown"
        hands.append(HandResult(converted, label, timestamp_ms))

    return hands
