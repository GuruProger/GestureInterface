"""Drawing of hand landmarks on camera frames using OpenCV primitives."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

from gestureinterface.types import HandResult

HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]

_CONNECTION_COLOR = (0, 220, 0)  # BGR green
_POINT_COLOR = (0, 0, 255)  # BGR red
_TEXT_COLOR = (0, 255, 255)  # BGR yellow


def draw_overlay(
    image: np.ndarray,
    hands: list[HandResult],
    fps: float | None = None,
    gesture: str | Mapping[str, str] | None = None,
    last_event: str | None = None,
) -> np.ndarray:
    """Draw hand skeletons, gesture labels, events and FPS directly on ``image``."""
    height, width = image.shape[:2]

    for hand in hands:
        points = [landmark.to_pixels(width, height) for landmark in hand.landmarks]
        for start, end in HAND_CONNECTIONS:
            if start < len(points) and end < len(points):
                cv2.line(image, points[start], points[end], _CONNECTION_COLOR, 2)
        for point in points:
            cv2.circle(image, point, 3, _POINT_COLOR, -1)
        if points:
            hand_label = f"{hand.handedness}: {hand.gesture} ({hand.gesture_score:.2f})"
            cv2.putText(
                image,
                hand_label,
                (points[0][0] + 8, points[0][1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                _TEXT_COLOR,
                1,
                cv2.LINE_AA,
            )

    if gesture is not None:
        if isinstance(gesture, Mapping):
            gesture_text = " ".join(f"{hand}={label}" for hand, label in gesture.items())
        else:
            gesture_text = gesture
        cv2.putText(
            image,
            f"Gesture: {gesture_text}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            _TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )

    if last_event is not None:
        cv2.putText(
            image,
            f"Event: {last_event}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            _TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )

    if fps is not None:
        cv2.putText(
            image,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            _TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )

    return image
