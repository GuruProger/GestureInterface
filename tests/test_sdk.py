import json

import numpy as np
import pytest

from gestureinterface.contracts import SessionContext, decode_event
from gestureinterface.events import GestureEvent
from gestureinterface.sdk import CallbackSink, GestureSession, JsonlSink, MultiSink
from gestureinterface.types import HandResult, Landmark


class _SequenceDetector:
    def __init__(self, hands: list[HandResult]) -> None:
        self._hands = list(hands)
        self.closed = False
        self.calls = 0

    def detect(self, image: np.ndarray) -> list[HandResult]:
        self.calls += 1
        return [self._hands.pop(0)] if self._hands else []

    def close(self) -> None:
        self.closed = True


class _Source:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)
        self.closed = False

    def read(self) -> np.ndarray | None:
        return self._frames.pop(0) if self._frames else None

    def close(self) -> None:
        self.closed = True


class _Sink:
    def __init__(self) -> None:
        self.events = []
        self.close_calls = 0

    def emit(self, event) -> None:
        self.events.append(event)

    def close(self) -> None:
        self.close_calls += 1


def _hand(gesture: str = "unknown", score: float = 0.0) -> HandResult:
    return HandResult(
        landmarks=[Landmark(0.5, 0.5, 0.0)] * 21,
        handedness="Right",
        timestamp_ms=0,
        gesture=gesture,
        gesture_score=score,
    )


def _frame() -> np.ndarray:
    return np.zeros((8, 8, 3), dtype=np.uint8)


def _confirm(session: GestureSession) -> None:
    for index in range(5):
        session.process(_frame(), index * 100 + 1)


def test_process_returns_raw_events_and_emits_wire_events():
    sink = _Sink()
    detector = _SequenceDetector([_hand("fist", 0.9)] * 5)
    session = GestureSession(detector=detector, sinks=[sink], session_id="sdk-session")

    events = []
    for index in range(5):
        events.extend(session.process(_frame(), index * 100))

    assert [(event.label, event.phase) for event in events] == [("fist", "start")]
    assert len(sink.events) == 1
    wire = sink.events[0]
    assert wire.schema_version == "1.0"
    assert wire.session_id == "sdk-session"
    assert wire.sequence == 1
    assert wire.label == "fist"
    assert wire.phase == "start"
    assert wire.event_id


def test_multiple_events_in_one_frame_get_distinct_ids_and_sequences():
    sink = _Sink()
    detector = _SequenceDetector([_hand("fist", 0.9)] * 5 + [_hand("palm", 0.9)] * 5)
    session = GestureSession(detector=detector, sinks=[sink])

    final = []
    for index in range(10):
        final = session.process(_frame(), index * 100)

    assert [(event.label, event.phase) for event in final] == [
        ("fist", "end"),
        ("palm", "start"),
    ]
    assert [wire.sequence for wire in sink.events] == [1, 2, 3]
    assert len({wire.event_id for wire in sink.events}) == 3


def test_jsonl_sink_writes_decodable_rows(tmp_path):
    path = tmp_path / "nested" / "events.jsonl"
    detector = _SequenceDetector([_hand("fist", 0.9)] * 5)
    session = GestureSession(detector=detector, sinks=[JsonlSink(path)], session_id="jsonl")

    _confirm(session)
    session.close()

    rows = [
        decode_event(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0].session_id == "jsonl"
    assert rows[0].sequence == 1
    assert rows[0].label == "fist"


def test_jsonl_sink_appends_to_an_existing_file(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text("previous session\n", encoding="utf-8")
    wire = SessionContext("append").wrap(GestureEvent("fist", 0.9, 1, "start"))

    sink = JsonlSink(path)
    sink.emit(wire)
    sink.close()

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "previous session"
    assert json.loads(lines[1])["session_id"] == "append"


def test_callback_sink_receives_each_event():
    received = []
    detector = _SequenceDetector([_hand("fist", 0.9)] * 5)
    session = GestureSession(
        detector=detector,
        sinks=[CallbackSink(received.append)],
    )

    for index in range(5):
        session.process(_frame(), index * 100)

    assert len(received) == 1
    assert received[0].label == "fist"


def test_multi_sink_fans_out_and_closes_all():
    first = _Sink()
    second = _Sink()
    detector = _SequenceDetector([_hand("fist", 0.9)] * 5)
    session = GestureSession(detector=detector, sinks=[MultiSink([first, second])])

    for index in range(5):
        session.process(_frame(), index * 100)
    session.close()

    assert len(first.events) == len(second.events) == 1
    assert first.events[0] == second.events[0]
    assert first.close_calls == 1
    assert second.close_calls == 1


def test_run_processes_a_fake_source_and_closes_resources():
    source = _Source([_frame(), _frame(), _frame()])
    detector = _SequenceDetector([_hand("unknown", 0.0)] * 3)
    session = GestureSession(source=source, detector=detector)

    processed = session.run(max_frames=3)

    assert processed == 3
    assert source.closed
    assert detector.closed


def test_run_emits_events_to_sinks():
    sink = _Sink()
    frames = [_frame() for _ in range(5)]
    source = _Source(frames)
    detector = _SequenceDetector([_hand("fist", 0.9)] * 5)
    session = GestureSession(source=source, detector=detector, sinks=[sink], session_id="run")

    processed = session.run(max_frames=5)

    assert processed == 5
    assert len(sink.events) == 1
    assert sink.events[0].label == "fist"
    assert sink.events[0].session_id == "run"


def test_close_is_idempotent():
    sink = _Sink()
    detector = _SequenceDetector([])
    session = GestureSession(detector=detector, sinks=[sink])

    session.close()
    session.close()

    assert sink.close_calls == 1
    assert detector.closed


def test_process_after_close_raises():
    session = GestureSession(detector=_SequenceDetector([]))
    session.close()

    with pytest.raises(RuntimeError):
        session.process(_frame(), 0)


def test_session_id_is_stable_and_returned_to_callers():
    sink = _Sink()
    detector = _SequenceDetector([_hand("fist", 0.9)] * 5)
    session = GestureSession(detector=detector, sinks=[sink], session_id="stable")

    for index in range(5):
        session.process(_frame(), index * 100)

    assert session.session_id == "stable"
    assert sink.events[0].session_id == "stable"


def test_jsonl_sink_output_loads_in_existing_evaluator(tmp_path):
    path = tmp_path / "events.jsonl"
    detector = _SequenceDetector([_hand("fist", 0.9)] * 5)
    session = GestureSession(detector=detector, sinks=[JsonlSink(path)], session_id="eval")

    for index in range(5):
        session.process(_frame(), index * 100)
    session.close()

    from scripts.evaluate_events import load_events

    events = load_events(path)
    assert len(events) == 1
    assert events[0].session_id == "eval"
    assert events[0].label == "fist"


def test_wire_event_carries_pipeline_handedness():
    sink = _Sink()
    detector = _SequenceDetector([_hand("fist", 0.9)] * 5)
    session = GestureSession(detector=detector, sinks=[sink])

    for index in range(5):
        session.process(_frame(), index * 100)

    wire = sink.events[0]
    assert wire.handedness == "left"
    assert wire.source is None
    assert wire.recorded_at is not None


def test_session_passes_num_hands_to_the_detector(monkeypatch):
    captured: dict[str, object] = {}

    class _FakeDetector:
        def __init__(self, *args: object, **kwargs: object) -> None:
            captured["args"] = args
            captured["kwargs"] = kwargs

        def detect(self, image: np.ndarray) -> list[HandResult]:
            return []

        def close(self) -> None:
            captured["closed"] = True

    monkeypatch.setattr("gestureinterface.detector.MPGestureDetector", _FakeDetector)

    session = GestureSession(num_hands=2)
    session.process(_frame(), 0)
    session.close()

    assert captured["kwargs"]["num_hands"] == 2
    assert captured["closed"] is True
