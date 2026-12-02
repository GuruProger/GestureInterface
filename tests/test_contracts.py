import json
import uuid
from dataclasses import replace
from pathlib import Path

import pytest

from gestureinterface.contracts import (
    EVENT_PHASES,
    GESTURE_LABELS,
    LEGACY_SCHEMA_VERSION,
    SCHEMA_VERSION,
    SessionContext,
    WireEvent,
    decode_event,
    encode_event,
)
from gestureinterface.events import GestureEvent
from scripts.evaluate_events import load_events

FIXTURES = Path(__file__).parent / "fixtures"
REQUIRED_KEYS = {
    "schema_version",
    "event_id",
    "session_id",
    "sequence",
    "timestamp_ms",
    "label",
    "phase",
    "confidence",
}


def _wire(**overrides: object) -> WireEvent:
    values = {
        "schema_version": SCHEMA_VERSION,
        "event_id": str(uuid.uuid4()),
        "session_id": "session-1",
        "sequence": 1,
        "timestamp_ms": 100,
        "label": "fist",
        "phase": "start",
        "confidence": 0.9,
    }
    values.update(overrides)
    return WireEvent(**values)


def test_contract_constants_cover_the_stable_vocabulary():
    assert SCHEMA_VERSION == "1.0"
    assert LEGACY_SCHEMA_VERSION == "0.x"
    assert set(GESTURE_LABELS) == {
        "fist",
        "palm",
        "pointing_up",
        "thumb_up",
        "thumb_down",
        "victory",
        "iloveyou",
        "swipe_left",
        "swipe_right",
        "swipe_up",
        "swipe_down",
    }
    assert set(EVENT_PHASES) == {"start", "end", "instant"}


def test_encode_decode_round_trip_with_optional_fields():
    event = _wire(
        recorded_at="2026-12-01T01:47:00.000Z",
        handedness="left",
        source={"name": "gestureinterface", "version": "0.1.0"},
    )

    encoded = encode_event(event)
    decoded = decode_event(encoded)

    assert decoded == event


def test_encoded_v1_contains_required_keys_and_is_compact():
    encoded = encode_event(_wire())
    row = json.loads(encoded)

    assert row.keys() >= REQUIRED_KEYS
    assert " " not in encoded
    assert row["schema_version"] == "1.0"


def test_optional_fields_are_omitted_when_absent():
    row = json.loads(encode_event(_wire()))

    assert "recorded_at" not in row
    assert "handedness" not in row
    assert "source" not in row


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", "2.0"),
        ("event_id", "not-a-uuid"),
        ("session_id", ""),
        ("sequence", 0),
        ("timestamp_ms", -1),
        ("label", "unknown"),
        ("phase", "hold"),
        ("confidence", 1.1),
        ("confidence", float("nan")),
        ("handedness", "both"),
        ("source", {"name": "gestureinterface"}),
    ],
)
def test_encode_rejects_invalid_fields(field: str, value: object):
    with pytest.raises(ValueError):
        encode_event(replace(_wire(), **{field: value}))


def test_decode_legacy_row_without_version():
    row = {
        "session_id": "legacy",
        "label": "fist",
        "phase": "start",
        "confidence": 0.9,
        "timestamp_ms": 1234,
    }

    decoded = decode_event(json.dumps(row))

    assert decoded.schema_version == LEGACY_SCHEMA_VERSION
    assert decoded.event_id == ""
    assert decoded.sequence == 0
    assert decoded.session_id == "legacy"
    assert decoded.label == "fist"


def test_decode_tolerates_unknown_extra_keys():
    row = json.loads(encode_event(_wire()))
    row["future_field"] = {"anything": True}

    decoded = decode_event(json.dumps(row))

    assert decoded.label == "fist"


def test_decode_v1_requires_event_id_and_sequence():
    row = json.loads(encode_event(_wire()))
    del row["event_id"]

    with pytest.raises(ValueError):
        decode_event(json.dumps(row))


def test_decode_v1_requires_phase_and_confidence():
    row = json.loads(encode_event(_wire()))
    del row["phase"]

    with pytest.raises(ValueError):
        decode_event(json.dumps(row))


def test_decode_rejects_malformed_json():
    with pytest.raises(ValueError):
        decode_event("{not json")


def test_decode_rejects_invalid_label():
    row = json.loads(encode_event(_wire()))
    row["label"] = "not-a-gesture"

    with pytest.raises(ValueError):
        decode_event(json.dumps(row))


def test_fixture_rows_decode():
    rows = [
        decode_event(line)
        for line in (FIXTURES / "events-v1.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert len(rows) == 2
    assert [row.sequence for row in rows] == [1, 2]
    assert rows[0].session_id == rows[1].session_id
    assert rows[0].recorded_at is not None


def test_schema_file_describes_v1():
    schema = json.loads(
        (Path(__file__).parents[1] / "docs/contracts/gesture-event-v1.schema.json").read_text(
            encoding="utf-8"
        )
    )

    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert set(schema["required"]) == REQUIRED_KEYS
    assert schema["properties"]["schema_version"]["const"] == "1.0"
    assert set(schema["properties"]["label"]["enum"]) == GESTURE_LABELS
    assert set(schema["properties"]["phase"]["enum"]) == EVENT_PHASES
    # v1 is additive-only: future optional fields must not invalidate old consumers' schemas.
    assert schema.get("additionalProperties", True) is not False


def test_session_context_sequences_ids_and_timestamps():
    context = SessionContext("session-1")

    first = context.wrap(GestureEvent("fist", 0.9, 10, "start"))
    second = context.wrap(GestureEvent("palm", 0.8, 20, "start"))

    assert context.sequence == 2
    assert [first.sequence, second.sequence] == [1, 2]
    assert first.event_id != second.event_id
    assert first.session_id == second.session_id == "session-1"
    assert first.schema_version == SCHEMA_VERSION
    assert first.recorded_at is not None
    assert first.recorded_at.endswith("Z")
    assert first.timestamp_ms == 10


def test_session_context_does_not_advance_sequence_on_invalid_event():
    context = SessionContext("session-1")

    with pytest.raises(ValueError):
        context.wrap(GestureEvent("unknown", 0.9, 10, "start"))

    assert context.sequence == 0
    first = context.wrap(GestureEvent("fist", 0.9, 10, "start"))
    assert first.sequence == 1


def test_session_context_uses_event_handedness():
    context = SessionContext("session-1")

    wire = context.wrap(GestureEvent("fist", 0.9, 10, "start", handedness="Left"))

    assert wire.handedness == "left"


def test_session_context_explicit_handedness_overrides_the_event():
    context = SessionContext("session-1")

    wire = context.wrap(
        GestureEvent("fist", 0.9, 10, "start", handedness="right"),
        handedness="left",
    )

    assert wire.handedness == "left"


def test_session_context_lowercases_handedness_before_validation():
    context = SessionContext("session-1")

    wire = context.wrap(GestureEvent("fist", 0.9, 10, "start"), handedness="RIGHT")

    assert wire.handedness == "right"


def test_encoded_rows_load_in_the_existing_evaluator(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(encode_event(_wire()) + "\n", encoding="utf-8")

    events = load_events(path)

    assert len(events) == 1
    assert events[0].session_id == "session-1"
    assert events[0].label == "fist"
    assert events[0].timestamp_ms == 100
