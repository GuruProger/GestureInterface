import numpy as np
import pytest

from gestureinterface.demo import FrameRate, process_frame, run
from gestureinterface.frame_source import StaticImageSource
from gestureinterface.types import HandResult, Landmark


class _DummyDetector:
    def __init__(self, hands: list[HandResult] | None = None) -> None:
        self.hands = hands or []
        self.closed = False
        self.calls = 0

    def detect(self, image: np.ndarray) -> list[HandResult]:
        self.calls += 1
        return self.hands

    def close(self) -> None:
        self.closed = True


def test_frame_rate_from_constant_intervals():
    rate = FrameRate()
    rate.update(0)

    rate.update(100)

    assert rate.update(200) == pytest.approx(10.0)


def test_frame_rate_zero_before_second_sample():
    assert FrameRate().update(0) == 0.0


def test_process_frame_draws_overlay_with_detection():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    hand = HandResult(
        landmarks=[Landmark(0.5, 0.5, 0.0)] * 21,
        handedness="Right",
        timestamp_ms=0,
    )
    detector = _DummyDetector([hand])

    result = process_frame(frame, detector, fps=25.0)

    assert result is frame
    assert detector.calls == 1
    assert np.any(frame != 0)


def test_run_exits_on_exhausted_source_and_closes_detector():
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 2
    detector = _DummyDetector()

    processed = run(StaticImageSource(frames), detector, display=False)

    assert processed == 2
    assert detector.closed


def test_run_respects_max_frames():
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 5
    detector = _DummyDetector()

    processed = run(StaticImageSource(frames), detector, display=False, max_frames=2)

    assert processed == 2
    assert detector.closed
