from gestureinterface.types import (
    STATIC_GESTURE_NAMES,
    UNKNOWN_GESTURE,
    HandResult,
    Landmark,
    hands_from_mediapipe,
    normalize_gesture,
    swap_handedness,
)


def test_to_pixels_center():
    assert Landmark(0.5, 0.5, 0.0).to_pixels(640, 480) == (320, 240)


def test_to_pixels_clamps_out_of_range():
    assert Landmark(1.5, -0.2, 0.0).to_pixels(640, 480) == (639, 0)


class _FakeLandmark:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.x = x
        self.y = y
        self.z = z


class _FakeCategory:
    def __init__(self, category_name: str, score: float = 1.0) -> None:
        self.category_name = category_name
        self.score = score


class _FakeResult:
    def __init__(
        self, hand_landmarks: list, handedness: list, gestures: list | None = None
    ) -> None:
        self.hand_landmarks = hand_landmarks
        self.handedness = handedness
        self.gestures = gestures if gestures is not None else []


def test_static_gesture_names_cover_seven_canned_gestures():
    assert STATIC_GESTURE_NAMES == {
        "Closed_Fist": "fist",
        "Open_Palm": "palm",
        "Pointing_Up": "pointing_up",
        "Thumb_Up": "thumb_up",
        "Thumb_Down": "thumb_down",
        "Victory": "victory",
        "ILoveYou": "iloveyou",
    }
    assert set(STATIC_GESTURE_NAMES.values()) == {
        "fist",
        "palm",
        "pointing_up",
        "thumb_up",
        "thumb_down",
        "victory",
        "iloveyou",
    }


def test_normalize_gesture_maps_known_raw_names():
    assert normalize_gesture("Closed_Fist") == "fist"
    assert normalize_gesture("ILoveYou") == "iloveyou"


def test_normalize_gesture_maps_none_and_unknown_to_unknown():
    assert normalize_gesture(None) == UNKNOWN_GESTURE == "unknown"
    assert normalize_gesture("Totally_Made_Up") == UNKNOWN_GESTURE
    assert normalize_gesture("None") == UNKNOWN_GESTURE


def test_hands_from_mediapipe_converts_detection():
    raw = _FakeResult(
        hand_landmarks=[[_FakeLandmark(0.1, 0.2, 0.0), _FakeLandmark(0.3, 0.4, 0.1)]],
        handedness=[[_FakeCategory("Left")]],
    )

    hands = hands_from_mediapipe(raw, timestamp_ms=1234)

    assert len(hands) == 1
    assert hands[0].landmarks == [Landmark(0.1, 0.2, 0.0), Landmark(0.3, 0.4, 0.1)]
    assert hands[0].handedness == "Left"
    assert hands[0].timestamp_ms == 1234
    assert hands[0].gesture == UNKNOWN_GESTURE
    assert hands[0].gesture_score == 0.0


def test_hands_from_mediapipe_reads_top_gesture():
    raw = _FakeResult(
        hand_landmarks=[[_FakeLandmark(0.1, 0.2, 0.0)]],
        handedness=[[_FakeCategory("Right")]],
        gestures=[[_FakeCategory("Victory", 0.87), _FakeCategory("Open_Palm", 0.12)]],
    )

    hands = hands_from_mediapipe(raw, timestamp_ms=42)

    assert hands[0].gesture == "victory"
    assert hands[0].gesture_score == 0.87


def test_hands_from_mediapipe_missing_gestures_default_to_unknown():
    raw = _FakeResult(
        hand_landmarks=[[_FakeLandmark(0.1, 0.2, 0.0)]],
        handedness=[[_FakeCategory("Left")]],
        gestures=[[]],
    )

    hands = hands_from_mediapipe(raw, timestamp_ms=1)

    assert hands[0].gesture == UNKNOWN_GESTURE
    assert hands[0].gesture_score == 0.0


def test_hands_from_mediapipe_empty_detection():
    assert hands_from_mediapipe(_FakeResult([], []), timestamp_ms=0) == []


def test_swap_handedness_flips_left_and_right():
    assert swap_handedness("Left") == "Right"
    assert swap_handedness("Right") == "Left"


def test_swap_handedness_leaves_other_labels_unchanged():
    assert swap_handedness("Unknown") == "Unknown"
    assert swap_handedness("") == ""
    assert swap_handedness("Ambidextrous") == "Ambidextrous"


def test_hand_result_fields_and_defaults():
    hand = HandResult(landmarks=[Landmark(0.0, 0.0, 0.0)], handedness="Right", timestamp_ms=7)

    assert hand.landmarks[0].x == 0.0
    assert hand.handedness == "Right"
    assert hand.timestamp_ms == 7
    assert hand.gesture == UNKNOWN_GESTURE
    assert hand.gesture_score == 0.0
