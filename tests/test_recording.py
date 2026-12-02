import json

from gestureinterface.events import GestureEvent
from gestureinterface.recording import EventRecorder, new_session_id

REQUIRED_KEYS = {"session_id", "label", "phase", "confidence", "timestamp_ms"}


def _read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_writes_one_json_object_per_event(tmp_path):
    path = tmp_path / "events.jsonl"

    with EventRecorder(path, session_id="session-1") as recorder:
        recorder.write(GestureEvent("fist", 0.9, 1234, "start"))

    rows = _read_rows(path)
    assert len(rows) == 1
    row = rows[0]
    assert row.keys() >= REQUIRED_KEYS
    assert row["session_id"] == "session-1"
    assert row["label"] == "fist"
    assert row["phase"] == "start"
    assert row["confidence"] == 0.9
    assert row["timestamp_ms"] == 1234


def test_writes_versioned_contract_metadata(tmp_path):
    path = tmp_path / "events.jsonl"

    with EventRecorder(path, session_id="session-1") as recorder:
        recorder.write(GestureEvent("fist", 0.9, 10, "start"))
        recorder.write(GestureEvent("fist", 0.9, 20, "end"))

    rows = _read_rows(path)
    assert [row["sequence"] for row in rows] == [1, 2]
    assert all(row["schema_version"] == "1.0" for row in rows)
    assert all(row["event_id"] for row in rows)
    assert rows[0]["event_id"] != rows[1]["event_id"]
    assert rows[0]["recorded_at"].endswith("Z")


def test_custom_session_id_is_used_for_every_row(tmp_path):
    path = tmp_path / "events.jsonl"

    with EventRecorder(path, session_id="fixed") as recorder:
        recorder.write(GestureEvent("fist", 0.9, 10, "start"))
        recorder.write(GestureEvent("fist", 0.9, 20, "end"))

    assert [row["session_id"] for row in _read_rows(path)] == ["fixed", "fixed"]


def test_auto_generates_a_non_empty_session_id(tmp_path):
    first = EventRecorder(tmp_path / "a.jsonl")
    second = EventRecorder(tmp_path / "b.jsonl")
    try:
        assert first.session_id
        assert second.session_id
        assert first.session_id != second.session_id
    finally:
        first.close()
        second.close()


def test_blank_session_id_is_replaced(tmp_path):
    with EventRecorder(tmp_path / "events.jsonl", session_id="") as recorder:
        assert recorder.session_id


def test_creates_missing_parent_directories(tmp_path):
    path = tmp_path / "nested" / "deeper" / "events.jsonl"

    with EventRecorder(path, session_id="s") as recorder:
        recorder.write(GestureEvent("palm", 0.5, 1, "start"))

    assert path.exists()


def test_context_manager_closes_the_file(tmp_path):
    path = tmp_path / "events.jsonl"

    with EventRecorder(path, session_id="s") as recorder:
        recorder.write(GestureEvent("palm", 0.5, 1, "start"))

    # Reading after the ``with`` proves the handle was closed and flushed.
    rows = _read_rows(path)
    assert rows[0]["label"] == "palm"


def test_multiple_events_are_separate_lines(tmp_path):
    path = tmp_path / "events.jsonl"

    with EventRecorder(path, session_id="s") as recorder:
        recorder.write(GestureEvent("fist", 0.9, 1, "start"))
        recorder.write(GestureEvent("fist", 0.9, 2, "end"))

    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_new_session_id_is_stable_shape():
    value = new_session_id()

    assert value
    assert "-" in value
    assert new_session_id() != value


def test_writes_handedness_from_the_event(tmp_path):
    path = tmp_path / "events.jsonl"

    with EventRecorder(path, session_id="s") as recorder:
        recorder.write(GestureEvent("fist", 0.9, 10, "start", handedness="left"))

    rows = _read_rows(path)
    assert rows[0]["handedness"] == "left"
