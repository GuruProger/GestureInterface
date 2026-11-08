from gestureinterface.types import HandResult, Landmark, hands_from_mediapipe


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
    def __init__(self, category_name: str) -> None:
        self.category_name = category_name


class _FakeResult:
    def __init__(self, hand_landmarks: list, handedness: list) -> None:
        self.hand_landmarks = hand_landmarks
        self.handedness = handedness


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


def test_hands_from_mediapipe_empty_detection():
    assert hands_from_mediapipe(_FakeResult([], []), timestamp_ms=0) == []


def test_hand_result_fields():
    hand = HandResult(landmarks=[Landmark(0.0, 0.0, 0.0)], handedness="Right", timestamp_ms=7)

    assert hand.landmarks[0].x == 0.0
    assert hand.handedness == "Right"
    assert hand.timestamp_ms == 7
