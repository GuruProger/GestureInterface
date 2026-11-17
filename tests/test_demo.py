import numpy as np
import pytest

from gestureinterface.demo import FrameRate, process_frame, run
from gestureinterface.frame_source import StaticImageSource
from gestureinterface.gesture_engine import GestureEngine
from gestureinterface.pipeline import GesturePipeline
from gestureinterface.swipe import SwipeDetector
from gestureinterface.types import HandResult, Landmark


class _DummyDetector:
    def __init__(self, hands: list[HandResult] | None = None) -> None:
        self.hands = hands or []
        self.closed = False
        self.calls = 0
        self.seen: list[np.ndarray] = []

    def detect(self, image: np.ndarray) -> list[HandResult]:
        self.calls += 1
        self.seen.append(image.copy())
        return self.hands

    def close(self) -> None:
        self.closed = True


class _SequenceDetector(_DummyDetector):
    """Return the next hand from the sequence on each ``detect`` call."""

    def __init__(self, hands: list[HandResult]) -> None:
        super().__init__()
        self._hands = list(hands)

    def detect(self, image: np.ndarray) -> list[HandResult]:
        super().detect(image)
        return [self._hands.pop(0)] if self._hands else []


class _DummySource:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self.closed = False

    def read(self) -> np.ndarray | None:
        return self._frames.pop(0) if self._frames else None

    def close(self) -> None:
        self.closed = True


def _hand(gesture: str = "unknown", score: float = 0.0) -> HandResult:
    return HandResult(
        landmarks=[Landmark(0.5, 0.5, 0.0)] * 21,
        handedness="Right",
        timestamp_ms=0,
        gesture=gesture,
        gesture_score=score,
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
    detector = _DummyDetector()

    process_frame(frame, detector, fps=None)

    assert np.array_equal(detector.seen[0], np.fliplr(frame))


def test_process_frame_handles_1x1_frame():
    frame = np.zeros((1, 1, 3), dtype=np.uint8)

    process_frame(frame, _DummyDetector([_hand()]), fps=None)


def test_pipeline_mirrors_before_detection():
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    frame[:, :3] = 255
    detector = _DummyDetector()
    pipeline = GesturePipeline(detector)

    pipeline.process(frame, timestamp_ms=0)

    assert np.array_equal(detector.seen[0], np.fliplr(frame))


def test_pipeline_handles_1x1_frame():
    frame = np.zeros((1, 1, 3), dtype=np.uint8)
    pipeline = GesturePipeline(_DummyDetector([_hand()]))

    annotated, events = pipeline.process(frame, timestamp_ms=0)

    assert annotated.shape == frame.shape
    assert events == []


def test_pipeline_surfaces_engine_start_event():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detector = _DummyDetector([_hand("fist", 0.9)])
    engine = GestureEngine(confirm_frames=3, release_frames=3)
    pipeline = GesturePipeline(detector, engine=engine)

    events = []
    for index in range(3):
        _, frame_events = pipeline.process(frame, timestamp_ms=index * 10)
        events.extend(frame_events)

    assert [(event.label, event.phase) for event in events] == [("fist", "start")]


def test_pipeline_surfaces_swipe_from_landmark_9():
    hands = []
    for x in (0.2, 0.3, 0.4, 0.5, 0.6):
        landmarks = [Landmark(0.5, 0.5, 0.0) for _ in range(21)]
        landmarks[9] = Landmark(x, 0.5, 0.0)
        hands.append(HandResult(landmarks, "Right", 0))
    pipeline = GesturePipeline(_SequenceDetector(hands), swipes=SwipeDetector())
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    events = []
    for index in range(5):
        _, frame_events = pipeline.process(frame, timestamp_ms=index * 20)
        events.extend(frame_events)

    assert [event.label for event in events] == ["swipe_right"]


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


def test_run_headless_prints_events(capsys):
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 5
    detector = _DummyDetector([_hand("fist", 0.9)])

    run(StaticImageSource(frames), detector, display=False)

    output = capsys.readouterr().out
    assert "event: fist (start, 0.90)" in output
