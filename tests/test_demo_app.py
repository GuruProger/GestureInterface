import json

import numpy as np
import pytest

from gestureinterface.demo_app import WINDOW_NAME, compose_view, run
from gestureinterface.slides import SlideDeck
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


class _FakeCameraSource:
    backend_name = "V4L2"
    width = 640
    height = 480
    fps = 30

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.closed = False

    def read(self) -> np.ndarray | None:
        return None

    def close(self) -> None:
        self.closed = True


def _hand(gesture: str = "unknown", score: float = 0.0, handedness: str = "Left") -> HandResult:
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
    handedness: str = "Left",
) -> HandResult:
    landmarks = [Landmark(0.5, 0.5, 0.0) for _ in range(21)]
    landmarks[9] = Landmark(x, y, 0.0)
    return HandResult(landmarks, handedness, 0, gesture, score)


def _fake_clock(monkeypatch: pytest.MonkeyPatch, count: int, step_ms: int = 33) -> None:
    """Drive ``demo_app.time`` at a deterministic frame cadence."""
    ticks = iter(range(0, step_ms * count, step_ms))
    monkeypatch.setattr(
        "gestureinterface.demo_app.time.perf_counter_ns",
        lambda: next(ticks) * 1_000_000,
    )


def test_window_name_constant():
    assert WINDOW_NAME == "GestureInterface Demo"


def test_compose_view_stacks_small_frames():
    left = np.zeros((4, 4, 3), dtype=np.uint8)
    right = np.ones((4, 4, 3), dtype=np.uint8)

    view = compose_view(left, right)

    assert view.shape == (4, 8, 3)
    assert np.array_equal(view[:, :4], left)
    assert np.array_equal(view[:, 4:], right)


def test_compose_view_stacks_full_frames():
    left = np.zeros((480, 640, 3), dtype=np.uint8)
    right = np.zeros((480, 640, 3), dtype=np.uint8)

    view = compose_view(left, right)

    assert view.shape == (480, 1280, 3)


def test_compose_view_rejects_mismatched_heights():
    left = np.zeros((4, 4, 3), dtype=np.uint8)
    right = np.zeros((5, 4, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        compose_view(left, right)


def test_compose_view_rejects_non_three_channel_frames():
    grey = np.zeros((4, 4), dtype=np.uint8)
    single = np.zeros((4, 4, 1), dtype=np.uint8)
    bgr = np.zeros((4, 4, 3), dtype=np.uint8)

    for bad in (grey, single):
        with pytest.raises(ValueError):
            compose_view(bad, bgr)
        with pytest.raises(ValueError):
            compose_view(bgr, bad)


def test_run_processes_frames_and_closes_resources(capsys):
    source = _DummySource([np.zeros((4, 4, 3), dtype=np.uint8)] * 2)
    detector = _DummyDetector()

    processed = run(source, detector, display=False)

    assert processed == 2
    assert source.closed
    assert detector.closed
    assert "FPS" in capsys.readouterr().out


def test_run_passes_swap_flag_to_pipeline(monkeypatch):
    import gestureinterface.demo_app as demo_app_module

    captured: dict[str, object] = {}

    class _SpyPipeline:
        def __init__(self, detector: object, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(demo_app_module, "GesturePipeline", _SpyPipeline)

    run(_DummySource([]), _DummyDetector(), display=False, swap_handedness=False)

    assert captured["swap_handedness"] is False


def test_run_fist_then_palm_resets_zoom(monkeypatch, capsys):
    hands = [_hand("fist", 0.9)] * 5 + [_hand("palm", 0.9)] * 5
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * len(hands)
    deck = SlideDeck()
    _fake_clock(monkeypatch, len(hands))

    processed = run(_DummySource(frames), _SequenceDetector(hands), display=False, deck=deck)

    assert processed == len(hands)
    assert deck.mode == "off"
    output = capsys.readouterr().out
    assert "event: fist (start" in output
    assert "event: palm (start" in output
    assert "demo: slide" in output
    assert "zoom=" in output


def test_run_fist_magnifies_and_follows_the_palm(monkeypatch, capsys):
    positions = [0.2, 0.25, 0.3, 0.35, 0.4, 0.6, 0.7]
    hands = [_hand_at(x, gesture="fist", score=0.9) for x in positions]
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * len(hands)
    deck = SlideDeck()
    _fake_clock(monkeypatch, len(hands))

    run(_DummySource(frames), _SequenceDetector(hands), display=False, deck=deck)

    assert deck.mode == "magnify"
    assert deck.zoom_center[0] == pytest.approx(positions[-1])
    assert deck.zoom_center[1] == pytest.approx(0.5)
    assert "zoom=magnify" in capsys.readouterr().out


def test_run_fist_to_iloveyou_locks_and_survives_hand_removal(monkeypatch, capsys):
    hands = [_hand("fist", 0.9)] * 5 + [_hand("iloveyou", 0.9)] * 6
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * (len(hands) + 6)
    deck = SlideDeck()
    _fake_clock(monkeypatch, len(frames))

    run(_DummySource(frames), _SequenceDetector(hands), display=False, deck=deck)

    assert deck.mode == "locked"
    output = capsys.readouterr().out
    assert "zoom=locked" in output
    assert "event: iloveyou (end" in output


def test_run_fist_gap_then_iloveyou_still_locks(monkeypatch, capsys):
    hands = [_hand("fist", 0.9)] * 5 + [_hand("unknown", 0.0)] * 5 + [_hand("iloveyou", 0.9)] * 6
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * len(hands)
    deck = SlideDeck()
    _fake_clock(monkeypatch, len(hands), step_ms=33)

    run(_DummySource(frames), _SequenceDetector(hands), display=False, deck=deck)

    assert deck.mode == "locked"
    assert "zoom=locked" in capsys.readouterr().out


def test_run_fist_long_gap_expires_grace_before_iloveyou(monkeypatch, capsys):
    hands = [_hand("fist", 0.9)] * 5 + [_hand("unknown", 0.0)] * 6 + [_hand("iloveyou", 0.9)] * 5
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * len(hands)
    deck = SlideDeck()
    _fake_clock(monkeypatch, len(hands), step_ms=100)

    run(_DummySource(frames), _SequenceDetector(hands), display=False, deck=deck)

    assert deck.mode == "off"
    assert "zoom=locked" not in capsys.readouterr().out


def test_run_palm_resets_a_locked_zoom(monkeypatch, capsys):
    hands = [_hand("fist", 0.9)] * 5 + [_hand("iloveyou", 0.9)] * 6 + [_hand("palm", 0.9)] * 5
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * len(hands)
    deck = SlideDeck()
    _fake_clock(monkeypatch, len(hands))

    run(_DummySource(frames), _SequenceDetector(hands), display=False, deck=deck)

    assert deck.mode == "off"
    assert deck.zoom_center == (0.5, 0.5)
    assert "zoom=off" in capsys.readouterr().out


def test_run_swipe_right_wraps_to_previous_slide(monkeypatch, capsys):
    # The settled-start pattern from tests/test_demo.py: a deliberate swipe begins
    # after the palm has held still, and the hand stays put during the post-roll.
    positions = [0.2] * 6 + [0.3, 0.4, 0.5, 0.6, 0.7] + [0.7] * 15
    hands = [_hand_at(x) for x in positions]
    frames = [np.zeros((480, 640, 3), dtype=np.uint8)] * len(hands)
    deck = SlideDeck()
    _fake_clock(monkeypatch, len(hands), step_ms=20)

    processed = run(_DummySource(frames), _SequenceDetector(hands), display=False, deck=deck)

    assert processed == len(hands)
    # swipe_right is "previous", so from the first slide it wraps to the last one.
    assert deck.index == deck.count - 1
    assert "event: swipe_right" in capsys.readouterr().out


def test_run_writes_events_jsonl(tmp_path):
    hands = [_hand("fist", 0.9)] * 5
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * len(hands)
    source = _DummySource(frames)
    detector = _SequenceDetector(hands)
    events_out = tmp_path / "events.jsonl"

    run(source, detector, display=False, events_out=events_out, session_id="session-1")

    rows = [json.loads(line) for line in events_out.read_text(encoding="utf-8").splitlines()]
    fist_rows = [row for row in rows if row["label"] == "fist" and row["phase"] == "start"]
    assert fist_rows
    assert fist_rows[0]["session_id"] == "session-1"
    assert source.closed
    assert detector.closed


def test_main_passes_events_out_and_session_id(monkeypatch, tmp_path):
    import gestureinterface.demo_app as demo_app_module

    captured: dict[str, object] = {}

    def fake_run(*_args: object, **kwargs: object) -> int:
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(demo_app_module, "CameraSource", _FakeCameraSource)
    monkeypatch.setattr(demo_app_module, "MPGestureDetector", lambda **_kw: _DummyDetector())
    monkeypatch.setattr(demo_app_module, "run", fake_run)

    events_out = tmp_path / "e.jsonl"
    demo_app_module.main(["--no-display", "--events-out", str(events_out), "--session-id", "s1"])

    assert captured["events_out"] == events_out
    assert captured["session_id"] == "s1"


def test_main_reports_camera_and_runs_headless(monkeypatch, capsys):
    import gestureinterface.demo_app as demo_app_module

    monkeypatch.setattr(demo_app_module, "CameraSource", _FakeCameraSource)
    monkeypatch.setattr(demo_app_module, "MPGestureDetector", lambda **_kw: _DummyDetector())

    demo_app_module.main(["--no-display"])

    output = capsys.readouterr().out
    assert "camera: index=0 backend=V4L2 640x480@30" in output
    assert "slides; swipe left/right to navigate" in output
    assert "fist=zoom, iloveyou=lock, palm=reset" in output
    assert "Processed 0 frames" in output


def test_main_passes_swap_handedness_default_true(monkeypatch):
    import gestureinterface.demo_app as demo_app_module

    captured: dict[str, object] = {}

    def fake_run(*_args: object, **kwargs: object) -> int:
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(demo_app_module, "CameraSource", _FakeCameraSource)
    monkeypatch.setattr(demo_app_module, "MPGestureDetector", lambda **_kw: _DummyDetector())
    monkeypatch.setattr(demo_app_module, "run", fake_run)

    demo_app_module.main(["--no-display"])

    assert captured["swap_handedness"] is True


def test_main_passes_swap_handedness_false_when_disabled(monkeypatch):
    import gestureinterface.demo_app as demo_app_module

    captured: dict[str, object] = {}

    def fake_run(*_args: object, **kwargs: object) -> int:
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(demo_app_module, "CameraSource", _FakeCameraSource)
    monkeypatch.setattr(demo_app_module, "MPGestureDetector", lambda **_kw: _DummyDetector())
    monkeypatch.setattr(demo_app_module, "run", fake_run)

    demo_app_module.main(["--no-display", "--no-swap-handedness"])

    assert captured["swap_handedness"] is False


def test_main_closes_detector_when_camera_fails(monkeypatch, capsys):
    import gestureinterface.demo_app as demo_app_module

    detector = _DummyDetector()

    def failing_camera(**_kwargs: object) -> _FakeCameraSource:
        raise RuntimeError("Failed to open camera 1 (is it connected?)")

    monkeypatch.setattr(demo_app_module, "CameraSource", failing_camera)
    monkeypatch.setattr(demo_app_module, "MPGestureDetector", lambda **_kw: detector)

    with pytest.raises(SystemExit) as exit_info:
        demo_app_module.main(["--camera-index", "1"])

    assert exit_info.value.code == 1
    assert detector.closed
    assert "camera 1" in capsys.readouterr().err


def test_default_control_hand_ignores_the_left_hand(monkeypatch):
    # MediaPipe "Right" is swapped to "left" by the pipeline, so the default
    # right-hand control ignores it.
    hands = [_hand("fist", 0.9, handedness="Right")] * 5
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * len(hands)
    deck = SlideDeck()
    _fake_clock(monkeypatch, len(hands))

    run(_DummySource(frames), _SequenceDetector(hands), display=False, deck=deck)

    assert deck.mode == "off"


def test_default_control_hand_magnifies_with_the_right_hand(monkeypatch):
    hands = [_hand("fist", 0.9, handedness="Left")] * 5
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * len(hands)
    deck = SlideDeck()
    _fake_clock(monkeypatch, len(hands))

    run(_DummySource(frames), _SequenceDetector(hands), display=False, deck=deck)

    assert deck.mode == "magnify"


def test_control_hand_left_drives_the_deck(monkeypatch):
    hands = [_hand("fist", 0.9, handedness="Right")] * 5
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * len(hands)
    deck = SlideDeck()
    _fake_clock(monkeypatch, len(hands))

    run(
        _DummySource(frames),
        _SequenceDetector(hands),
        display=False,
        deck=deck,
        control_hand="left",
    )

    assert deck.mode == "magnify"


def test_control_hand_both_applies_every_hand(monkeypatch):
    hands = [_hand("fist", 0.9, handedness="Right")] * 5
    frames = [np.zeros((4, 4, 3), dtype=np.uint8)] * len(hands)
    deck = SlideDeck()
    _fake_clock(monkeypatch, len(hands))

    run(
        _DummySource(frames),
        _SequenceDetector(hands),
        display=False,
        deck=deck,
        control_hand="both",
    )

    assert deck.mode == "magnify"


def test_main_passes_control_hand_and_max_hands(monkeypatch):
    import gestureinterface.demo_app as demo_app_module

    captured_run: dict[str, object] = {}
    captured_detector: list[dict[str, object]] = []

    def fake_run(*_args: object, **kwargs: object) -> int:
        captured_run.update(kwargs)
        return 0

    def fake_detector(**kwargs: object) -> _DummyDetector:
        captured_detector.append(kwargs)
        return _DummyDetector()

    monkeypatch.setattr(demo_app_module, "CameraSource", _FakeCameraSource)
    monkeypatch.setattr(demo_app_module, "MPGestureDetector", fake_detector)
    monkeypatch.setattr(demo_app_module, "run", fake_run)

    demo_app_module.main(["--no-display"])
    demo_app_module.main(["--no-display", "--control-hand", "left", "--max-hands", "1"])

    assert captured_run["control_hand"] == "left"
    assert captured_detector[0]["num_hands"] == 2
    assert captured_detector[1]["num_hands"] == 1
