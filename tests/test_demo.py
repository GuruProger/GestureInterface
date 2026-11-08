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


class _CapturingDetector(_DummyDetector):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[np.ndarray] = []

    def detect(self, image: np.ndarray) -> list[HandResult]:
        self.seen.append(image.copy())
        return super().detect(image)


class _DummySource:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self.closed = False

    def read(self) -> np.ndarray | None:
        return self._frames.pop(0) if self._frames else None

    def close(self) -> None:
        self.closed = True


def _hand() -> HandResult:
    return HandResult(
        landmarks=[Landmark(0.5, 0.5, 0.0)] * 21,
        handedness="Right",
        timestamp_ms=0,
    )


def test_frame_rate_from_constant_intervals():
    rate = FrameRate()
    rate.update(0)

    rate.update(100)

    assert rate.update(200) == pytest.approx(10.0)


def test_frame_rate_zero_before_second_sample():
    assert FrameRate().update(0) == 0.0


def test_process_frame_draws_overlay_with_detection():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detector = _DummyDetector([_hand()])

    result = process_frame(frame, detector, fps=25.0)

    assert result.shape == frame.shape
    assert detector.calls == 1
    assert np.any(result != 0)


def test_process_frame_mirrors_input_for_selfie_view():
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    frame[:, :3] = 255
    detector = _CapturingDetector()

    process_frame(frame, detector, fps=None)

    assert np.array_equal(detector.seen[0], np.fliplr(frame))


def test_process_frame_handles_1x1_frame():
    frame = np.zeros((1, 1, 3), dtype=np.uint8)

    process_frame(frame, _DummyDetector([_hand()]), fps=None)


def test_run_exits_on_exhausted_source_and_closes_everything():
    source = _DummySource([np.zeros((4, 4, 3), dtype=np.uint8)] * 2)
    detector = _DummyDetector()

    processed = run(source, detector, display=False)

    assert processed == 2
    assert source.closed
    assert detector.closed


def test_run_respects_max_frames():
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 5
    detector = _DummyDetector()

    processed = run(StaticImageSource(frames), detector, display=False, max_frames=2)

    assert processed == 2
    assert detector.closed


def test_run_headless_prints_fps(capsys):
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 3
    detector = _DummyDetector()

    run(StaticImageSource(frames), detector, display=False)

    output = capsys.readouterr().out
    assert "FPS" in output
