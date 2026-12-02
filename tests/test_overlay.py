import cv2
import numpy as np

from gestureinterface import overlay as overlay_module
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


def _capture_text(monkeypatch):
    """Record every string passed to cv2.putText while drawing."""
    texts: list[str] = []
    real_put_text = cv2.putText

    def capture(image, text, org, *args):
        texts.append(text)
        return real_put_text(image, text, org, *args)

    monkeypatch.setattr(overlay_module.cv2, "putText", capture)
    return texts


def test_overlay_draws_stable_gesture_and_event_labels(monkeypatch):
    texts = _capture_text(monkeypatch)
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    draw_overlay(image, [], fps=30.0, gesture="fist", last_event="fist (start)")

    assert "Gesture: fist" in texts
    assert "Event: fist (start)" in texts
    assert "FPS: 30.0" in texts
    assert np.any(image[40:120, 0:240] != 0)


def test_hand_label_includes_gesture_and_score(monkeypatch):
    texts = _capture_text(monkeypatch)
    hand = _full_hand()
    hand.gesture = "victory"
    hand.gesture_score = 0.87
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    draw_overlay(image, [hand])

    assert "Right: victory (0.87)" in texts


def test_overlay_renders_per_hand_gesture_mapping(monkeypatch):
    texts = _capture_text(monkeypatch)
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    draw_overlay(image, [], gesture={"left": "palm", "right": "fist"})

    assert "Gesture: left=palm right=fist" in texts
