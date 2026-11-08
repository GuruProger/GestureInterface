import numpy as np

from gestureinterface.overlay import HAND_CONNECTIONS, draw_overlay
from gestureinterface.types import HandResult, Landmark


def _full_hand() -> HandResult:
    landmarks = [Landmark(0.2 + 0.03 * i, 0.2 + 0.03 * i, 0.0) for i in range(21)]
    return HandResult(landmarks=landmarks, handedness="Right", timestamp_ms=0)


def test_hand_connections_cover_21_landmarks():
    assert len(HAND_CONNECTIONS) == 21
    assert all(0 <= start <= 20 and 0 <= end <= 20 for start, end in HAND_CONNECTIONS)
    assert {index for pair in HAND_CONNECTIONS for index in pair} == set(range(21))


def test_empty_hands_without_fps_leaves_image_unchanged():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    original = image.copy()

    draw_overlay(image, [])

    assert np.array_equal(image, original)


def test_hand_landmarks_are_drawn():
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    draw_overlay(image, [_full_hand()])

    assert np.any(image != 0)


def test_fps_text_is_drawn():
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    draw_overlay(image, [], fps=30.0)

    assert np.any(image[0:40, 0:160] != 0)


def test_tiny_frame_does_not_raise():
    image = np.zeros((1, 1, 3), dtype=np.uint8)

    draw_overlay(image, [_full_hand()], fps=12.3)
