"""Hand landmark data types and conversion from MediaPipe task results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

UNKNOWN_GESTURE = "unknown"

# MediaPipe Gesture Recognizer category names -> stable snake_case labels.
STATIC_GESTURE_NAMES: dict[str, str] = {
    "Closed_Fist": "fist",
    "Open_Palm": "palm",
    "Pointing_Up": "pointing_up",
    "Thumb_Up": "thumb_up",
    "Thumb_Down": "thumb_down",
    "Victory": "victory",
    "ILoveYou": "iloveyou",
}


def normalize_gesture(name: str | None) -> str:
    """Map a raw recognizer category name to a stable label, defaulting to ``unknown``."""
    if name is None:
        return UNKNOWN_GESTURE
    return STATIC_GESTURE_NAMES.get(name, UNKNOWN_GESTURE)


_HANDEDNESS_SWAP: dict[str, str] = {"Left": "Right", "Right": "Left"}


def swap_handedness(label: str) -> str:
    """Flip a MediaPipe handedness label to compensate for the selfie mirror."""
    return _HANDEDNESS_SWAP.get(label, label)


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
    """One detected hand with its landmarks and canned gesture."""

    landmarks: list[Landmark]
    handedness: str
    timestamp_ms: int
    gesture: str = UNKNOWN_GESTURE
    gesture_score: float = 0.0


def hands_from_mediapipe(raw: Any, timestamp_ms: int) -> list[HandResult]:
    """Convert a MediaPipe GestureRecognizerResult into plain :class:`HandResult` objects."""
    hands: list[HandResult] = []
    hand_landmarks = getattr(raw, "hand_landmarks", [])
    handedness = getattr(raw, "handedness", [])
    gestures = getattr(raw, "gestures", [])

    for index, landmarks in enumerate(hand_landmarks):
        converted = [Landmark(float(lm.x), float(lm.y), float(lm.z)) for lm in landmarks]
        categories = handedness[index] if index < len(handedness) else []
        label = categories[0].category_name if categories else "Unknown"

        gesture_categories = gestures[index] if index < len(gestures) else []
        if gesture_categories:
            top = gesture_categories[0]
            gesture = normalize_gesture(getattr(top, "category_name", None))
            gesture_score = float(getattr(top, "score", 0.0))
        else:
            gesture = UNKNOWN_GESTURE
            gesture_score = 0.0

        hands.append(HandResult(converted, label, timestamp_ms, gesture, gesture_score))

    return hands
