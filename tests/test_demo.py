import json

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


class _PatternDetector(_DummyDetector):
    """Return the next hand list (which may be empty) on each ``detect`` call."""

    def __init__(self, pattern: list[list[HandResult]]) -> None:
        super().__init__()
        self._pattern = list(pattern)

    def detect(self, image: np.ndarray) -> list[HandResult]:
        super().detect(image)
        return self._pattern.pop(0) if self._pattern else []


class _DummySource:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self.closed = False

    def read(self) -> np.ndarray | None:
        return self._frames.pop(0) if self._frames else None

    def close(self) -> None:
        self.closed = True


def _hand(gesture: str = "unknown", score: float = 0.0, handedness: str = "Right") -> HandResult:
    return HandResult(
        landmarks=[Landmark(0.5, 0.5, 0.0)] * 21,
        handedness=handedness,
        timestamp_ms=0,
        gesture=gesture,
        gesture_score=score,
    )


def _hand_at(
    x: float,
    y: float = 0.5,
    gesture: str = "unknown",
    score: float = 0.0,
    handedness: str = "Right",
) -> HandResult:
    landmarks = [Landmark(0.5, 0.5, 0.0) for _ in range(21)]
    landmarks[9] = Landmark(x, y, 0.0)
    return HandResult(landmarks, handedness, 0, gesture, score)


def _fake_clock(monkeypatch, count: int, step_ms: int = 33) -> None:
    """Drive ``demo.time`` at a deterministic frame cadence."""
    ticks = iter(range(0, step_ms * count, step_ms))
    monkeypatch.setattr(
        "gestureinterface.demo.time.perf_counter_ns", lambda: next(ticks) * 1_000_000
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


def test_pipeline_swaps_handedness_by_default():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    hand = _hand()  # MediaPipe reported "Right" for the mirrored image.
    pipeline = GesturePipeline(_DummyDetector([hand]))

    pipeline.process(frame, timestamp_ms=0)

    assert pipeline.last_hands[0].handedness == "Left"


def test_pipeline_does_not_mutate_detector_hands():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    hand = _hand()
    pipeline = GesturePipeline(_DummyDetector([hand]))

    pipeline.process(frame, timestamp_ms=0)

    assert hand.handedness == "Right"


def test_pipeline_can_disable_handedness_swap():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    hand = _hand()
    pipeline = GesturePipeline(_DummyDetector([hand]), swap_handedness=False)

    pipeline.process(frame, timestamp_ms=0)

    assert pipeline.last_hands[0].handedness == "Right"


def test_pipeline_does_not_toggle_handedness_across_frames():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    hand = _hand()
    detector = _DummyDetector([hand])  # same HandResult reused every frame
    pipeline = GesturePipeline(detector)

    pipeline.process(frame, timestamp_ms=0)
    first = pipeline.last_hands[0].handedness
    pipeline.process(frame, timestamp_ms=1)
    second = pipeline.last_hands[0].handedness

    assert first == "Left"
    assert second == "Left"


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
    # A deliberate swipe starts from a settled palm; without the still prefix the
    # settled-start gate correctly treats the motion as a hand entering the frame.
    # The hand stays at the end of the swipe: post-roll confirmation needs it.
    positions = [0.2] * 6 + [0.3, 0.4, 0.5, 0.6, 0.7] + [0.7] * 15
    hands = [_hand_at(x) for x in positions]
    pipeline = GesturePipeline(_SequenceDetector(hands), swipes=SwipeDetector())
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    events = []
    for index in range(len(hands)):
        _, frame_events = pipeline.process(frame, timestamp_ms=index * 20)
        events.extend(frame_events)

    assert [event.label for event in events] == ["swipe_right"]


def test_pipeline_pose_change_suppresses_swipe():
    positions = [0.2, 0.2, 0.2, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    gestures = ["palm", "palm", "palm", "palm", "palm", "palm", "palm", "iloveyou", "iloveyou"]
    hands = [_hand_at(x, gesture=gesture) for x, gesture in zip(positions, gestures, strict=True)]
    pipeline = GesturePipeline(_SequenceDetector(hands), swipes=SwipeDetector())
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    events = []
    for index in range(len(hands)):
        _, frame_events = pipeline.process(frame, timestamp_ms=index * 20)
        events.extend(frame_events)

    assert [event.label for event in events if event.label.startswith("swipe_")] == []


def test_run_exits_on_exhausted_source_and_closes_everything():
    source = _DummySource([np.zeros((4, 4, 3), dtype=np.uint8)] * 2)
    detector = _DummyDetector()

    processed = run(source, detector, display=False)

    assert processed == 2
    assert source.closed
    assert detector.closed


def test_run_passes_swap_flag_to_pipeline(monkeypatch):
    import gestureinterface.demo as demo_module

    captured: dict[str, object] = {}

    class _SpyPipeline:
        def __init__(self, detector: object, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(demo_module, "GesturePipeline", _SpyPipeline)

    run(_DummySource([]), _DummyDetector(), display=False, swap_handedness=False)

    assert captured["swap_handedness"] is False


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


def test_run_writes_events_jsonl(tmp_path):
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 5
    source = StaticImageSource(frames)
    detector = _DummyDetector([_hand("fist", 0.9)])
    events_out = tmp_path / "events.jsonl"

    run(source, detector, display=False, events_out=events_out, session_id="session-1")

    rows = [json.loads(line) for line in events_out.read_text(encoding="utf-8").splitlines()]
    fist_rows = [row for row in rows if row["label"] == "fist" and row["phase"] == "start"]
    assert fist_rows
    row = fist_rows[0]
    assert row["session_id"] == "session-1"
    assert row["confidence"] == pytest.approx(0.9)
    assert isinstance(row["timestamp_ms"], int)
    assert source._frames == []
    assert detector.closed


def test_run_swipe_debug_prints_diagnostics_headless(capsys):
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 6
    detector = _DummyDetector([_hand()])

    run(StaticImageSource(frames), detector, display=False, swipe_debug=True)

    output = capsys.readouterr().out
    assert "swipe-debug:" in output
    assert "rejected=samples" in output
    assert " t=" in output
    assert " pose=" in output


def test_run_swipe_debug_reports_hand_loss_and_return(monkeypatch, capsys):
    _fake_clock(monkeypatch, 6)
    pattern = [[_hand()], [_hand()], [], [], [_hand()]]
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 5

    run(StaticImageSource(frames), _PatternDetector(pattern), display=False, swipe_debug=True)

    output = capsys.readouterr().out
    assert "swipe-debug: hand-lost t=" in output
    assert "swipe-debug: hand-found t=" in output


def test_run_swipe_debug_reports_direction_when_it_fires(monkeypatch, capsys):
    # The hand stays at the end of the swipe: post-roll confirmation needs it.
    positions = [0.2] * 6 + [0.3, 0.4, 0.5, 0.6, 0.7] + [0.7] * 15
    hands = [_hand_at(x) for x in positions]
    source = _DummySource([np.zeros((480, 640, 3), dtype=np.uint8)] * len(hands))
    _fake_clock(monkeypatch, len(hands))
    monkeypatch.setattr("gestureinterface.demo.cv2.imshow", lambda *_a, **_k: None)
    monkeypatch.setattr("gestureinterface.demo.cv2.waitKey", lambda *_a, **_k: -1)
    monkeypatch.setattr("gestureinterface.demo.cv2.destroyAllWindows", lambda: None)

    run(source, _SequenceDetector(hands), display=True, swipes=SwipeDetector(), swipe_debug=True)

    output = capsys.readouterr().out
    assert "event: swipe_right (instant" in output
    assert "swipe-debug: dir=swipe_right" in output
    assert "rejected=fired" in output


def test_run_swipe_debug_never_repeats_an_unchanged_window(monkeypatch, capsys):
    _fake_clock(monkeypatch, 60)
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 40

    run(StaticImageSource(frames), _DummyDetector([_hand()]), display=False, swipe_debug=True)

    lines = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith("swipe-debug:")
    ]
    assert lines
    assert len(lines) == len(set(lines))


class _FakeCameraSource:
    usage: list[dict[str, object]] = []

    backend_name = "V4L2"
    width = 640
    height = 480
    fps = 30

    def __init__(self, **kwargs: object) -> None:
        self.__class__.usage.append(kwargs)
        self.closed = False

    def read(self) -> np.ndarray | None:
        return None

    def close(self) -> None:
        self.closed = True


class _FfmpegCameraSource(_FakeCameraSource):
    backend_name = "FFMPEG"


def test_main_reports_camera_backend_and_negotiated_format(monkeypatch, capsys):
    import gestureinterface.demo as demo_module

    monkeypatch.setattr(demo_module, "CameraSource", _FakeCameraSource)
    monkeypatch.setattr(demo_module, "MPGestureDetector", lambda **_kw: _DummyDetector())

    demo_module.main(["--no-display"])

    output = capsys.readouterr().out
    assert "camera: index=0 backend=V4L2 640x480@30" in output


def test_main_warns_when_camera_uses_ffmpeg_backend(monkeypatch, capsys):
    import gestureinterface.demo as demo_module

    monkeypatch.setattr(demo_module, "CameraSource", _FfmpegCameraSource)
    monkeypatch.setattr(demo_module, "MPGestureDetector", lambda **_kw: _DummyDetector())

    demo_module.main(["--no-display"])

    error = capsys.readouterr().err
    assert "FFMPEG" in error
    assert "latency" in error


def test_main_passes_swap_handedness_default_true(monkeypatch):
    import gestureinterface.demo as demo_module

    captured: dict[str, object] = {}

    def fake_run(*_args: object, **kwargs: object) -> int:
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(demo_module, "CameraSource", _FakeCameraSource)
    monkeypatch.setattr(demo_module, "MPGestureDetector", lambda **_kw: _DummyDetector())
    monkeypatch.setattr(demo_module, "run", fake_run)

    demo_module.main(["--no-display"])

    assert captured["swap_handedness"] is True


def test_main_passes_swap_handedness_false_when_disabled(monkeypatch):
    import gestureinterface.demo as demo_module

    captured: dict[str, object] = {}

    def fake_run(*_args: object, **kwargs: object) -> int:
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(demo_module, "CameraSource", _FakeCameraSource)
    monkeypatch.setattr(demo_module, "MPGestureDetector", lambda **_kw: _DummyDetector())
    monkeypatch.setattr(demo_module, "run", fake_run)

    demo_module.main(["--no-display", "--no-swap-handedness"])

    assert captured["swap_handedness"] is False


def test_main_passes_events_out_and_session_id(monkeypatch, tmp_path):
    import gestureinterface.demo as demo_module

    captured: dict[str, object] = {}

    def fake_run(*_args: object, **kwargs: object) -> int:
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(demo_module, "CameraSource", _FakeCameraSource)
    monkeypatch.setattr(demo_module, "MPGestureDetector", lambda **_kw: _DummyDetector())
    monkeypatch.setattr(demo_module, "run", fake_run)

    events_out = tmp_path / "e.jsonl"
    demo_module.main(["--no-display", "--events-out", str(events_out), "--session-id", "s1"])

    assert captured["events_out"] == events_out
    assert captured["session_id"] == "s1"


def test_main_closes_detector_when_camera_fails_to_open(monkeypatch, capsys):
    import gestureinterface.demo as demo_module

    detector = _DummyDetector()

    def failing_camera(**_kwargs: object) -> _FakeCameraSource:
        raise RuntimeError("Failed to open camera 1 (is it connected?)")

    monkeypatch.setattr(demo_module, "CameraSource", failing_camera)
    monkeypatch.setattr(demo_module, "MPGestureDetector", lambda **_kw: detector)

    with pytest.raises(SystemExit) as exit_info:
        demo_module.main(["--camera-index", "1"])

    assert exit_info.value.code == 1
    assert detector.closed
    assert "camera 1" in capsys.readouterr().err


def test_run_swipe_debug_rejects_a_hand_leaving_after_the_motion(monkeypatch, capsys):
    """The remove-your-hand artifact: an exit motion must not be reported as a swipe."""
    positions = [0.2] * 6 + [0.3, 0.4, 0.5, 0.6, 0.7]
    pattern = [[_hand_at(x)] for x in positions] + [[] for _ in range(20)]
    _fake_clock(monkeypatch, len(pattern), step_ms=20)

    run(
        _DummySource([np.zeros((480, 640, 3), dtype=np.uint8)] * len(pattern)),
        _PatternDetector(pattern),
        display=False,
        swipe_debug=True,
    )

    output = capsys.readouterr().out
    assert "event: swipe" not in output
    assert "rejected=postroll" in output
    assert "rejected=exit" in output


def test_pipeline_tracks_two_hands_independently():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    fist = _hand("fist", 0.9, handedness="Right")  # swapped to left
    palm = _hand("palm", 0.9, handedness="Left")  # swapped to right
    detector = _DummyDetector([fist, palm])
    engines = {"right": GestureEngine(3, 3), "left": GestureEngine(3, 3)}
    pipeline = GesturePipeline(detector, engines=engines)

    events = []
    for index in range(3):
        _, frame_events = pipeline.process(frame, timestamp_ms=index * 10)
        events.extend(frame_events)

    assert [(event.label, event.handedness) for event in events] == [
        ("fist", "left"),
        ("palm", "right"),
    ]
    assert pipeline.engines["left"].active == "fist"
    assert pipeline.engines["right"].active == "palm"


def test_pipeline_releases_only_the_missing_hand():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    fist = _hand("fist", 0.9, handedness="Right")  # swapped to left
    palm = _hand("palm", 0.9, handedness="Left")  # swapped to right
    pattern = [[fist, palm]] * 3 + [[fist]] * 3
    engines = {"left": GestureEngine(3, 3), "right": GestureEngine(3, 3)}
    pipeline = GesturePipeline(_PatternDetector(pattern), engines=engines)

    events = []
    for index in range(6):
        _, frame_events = pipeline.process(frame, timestamp_ms=index * 10)
        events.extend(frame_events)

    assert [(event.label, event.phase, event.handedness) for event in events] == [
        ("fist", "start", "left"),
        ("palm", "start", "right"),
        ("palm", "end", "right"),
    ]
    assert pipeline.engines["left"].active == "fist"
    assert pipeline.engines["right"].active == "unknown"


def test_pipeline_swipe_is_attributed_to_the_moving_hand():
    positions = [0.2] * 6 + [0.3, 0.4, 0.5, 0.6, 0.7] + [0.7] * 15
    pattern = [
        [
            _hand_at(x, handedness="Right"),  # swapped to left, moving
            _hand_at(0.9, handedness="Left"),  # swapped to right, still
        ]
        for x in positions
    ]
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    pipeline = GesturePipeline(_PatternDetector(pattern), swipes=SwipeDetector())

    events = []
    for index in range(len(pattern)):
        _, frame_events = pipeline.process(frame, timestamp_ms=index * 20)
        events.extend(frame_events)

    swipes = [event for event in events if event.label.startswith("swipe_")]
    assert [event.label for event in swipes] == ["swipe_right"]
    assert [event.handedness for event in swipes] == ["left"]


def test_pipeline_events_carry_lowercase_handedness():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    detector = _DummyDetector([_hand("fist", 0.9)])  # "Right" -> swapped "Left"
    pipeline = GesturePipeline(detector, engine=GestureEngine(3, 3))

    events = []
    for index in range(3):
        _, frame_events = pipeline.process(frame, timestamp_ms=index * 10)
        events.extend(frame_events)

    assert events[0].handedness == "left"


def test_run_headless_event_includes_handedness(capsys):
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 5
    detector = _DummyDetector([_hand("fist", 0.9)])

    run(StaticImageSource(frames), detector, display=False)

    output = capsys.readouterr().out
    assert "event: fist (start, 0.90) hand=left t=" in output


def test_run_swipe_debug_prints_per_hand_keys(capsys):
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * 6
    detector = _DummyDetector([_hand()])

    run(StaticImageSource(frames), detector, display=False, swipe_debug=True)

    output = capsys.readouterr().out
    assert "swipe-debug:" in output
    assert "hand=left" in output


def test_main_passes_max_hands(monkeypatch):
    import gestureinterface.demo as demo_module

    captured: list[dict[str, object]] = []

    def fake_detector(**kwargs: object) -> _DummyDetector:
        captured.append(kwargs)
        return _DummyDetector()

    monkeypatch.setattr(demo_module, "CameraSource", _FakeCameraSource)
    monkeypatch.setattr(demo_module, "MPGestureDetector", fake_detector)
    monkeypatch.setattr(demo_module, "run", lambda *_a, **_k: 0)

    demo_module.main(["--no-display"])
    demo_module.main(["--no-display", "--max-hands", "1"])

    assert captured[0]["num_hands"] == 2
    assert captured[1]["num_hands"] == 1


def test_pipeline_clones_custom_engine_tuning_for_the_second_hand():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    fist = _hand("fist", 0.9, handedness="Right")  # swapped to left
    palm = _hand("palm", 0.9, handedness="Left")  # swapped to right
    pipeline = GesturePipeline(_DummyDetector([fist, palm]), engine=GestureEngine(3, 3))

    events = []
    for index in range(3):
        _, frame_events = pipeline.process(frame, timestamp_ms=index * 10)
        events.extend(frame_events)

    assert [(event.label, event.handedness) for event in events] == [
        ("fist", "left"),
        ("palm", "right"),
    ]
