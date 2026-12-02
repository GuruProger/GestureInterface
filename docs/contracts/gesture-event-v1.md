# Gesture event contract v1

Status: **stable**. This document freezes the flat JSONL event shape emitted by
GestureInterface. The machine-readable version is
[`gesture-event-v1.schema.json`](./gesture-event-v1.schema.json); golden rows
live in `tests/fixtures/events-v1.jsonl`.

## Example

```json
{
  "schema_version": "1.0",
  "event_id": "6f1c2a9e-7d4b-4f0e-9a51-2c8b7d1e3f40",
  "session_id": "20261201T014700Z-1a2b3c4d",
  "sequence": 42,
  "timestamp_ms": 123456,
  "label": "swipe_left",
  "phase": "instant",
  "confidence": 0.87,
  "recorded_at": "2026-12-01T01:47:00.000Z",
  "handedness": "right",
  "source": {"name": "gestureinterface", "version": "0.1.0"}
}
```

JSONL encoding is one compact JSON object per line, UTF-8, with `\n` separators.
Blank lines are ignored by readers.

## Fields

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `schema_version` | string | yes | Contract version. Exactly `"1.0"` for new records. |
| `event_id` | string | yes | UUID4 unique to this event. |
| `session_id` | string | yes | Stable id for one capture session. |
| `sequence` | integer | yes | Monotonic per-session counter starting at 1. |
| `timestamp_ms` | integer | yes | Monotonic session clock in milliseconds; not wall-clock time. |
| `label` | string | yes | Stable gesture label (see below). |
| `phase` | string | yes | `start`, `end` or `instant`. |
| `confidence` | number | yes | Algorithm confidence in `[0, 1]`; not a calibrated probability. |
| `recorded_at` | string | no | ISO-8601 UTC wall-clock time for correlating a session. |
| `handedness` | string | no | Lowercase `left`, `right` or `unknown`; identifies the event stream when the producer assigns it. |
| `source` | object | no | `{name, version}` of the producing component. |

`label` is one of:

```
fist palm pointing_up thumb_up thumb_down victory iloveyou
swipe_left swipe_right swipe_up swipe_down
```

`phase` is one of:

- `start` — a static gesture became stable.
- `end` — a static gesture was released or replaced.
- `instant` — a swipe was detected; there is no start/end pair.

`unknown` is an internal pipeline state and is never emitted as a contract event.

`handedness` is always lowercase. Producers may omit it; the pipeline sets it to
`left`, `right` or `unknown`, naming the hand stream the event belongs to. The
pipeline supports up to two hands at once; each hand keeps independent
gesture-engine and swipe-detector state and emits its own `start`/`end`/`instant`
events into the same session. Duplicate per-frame handedness labels are an
internal fallback and never appear in `handedness`.

## Invariants

- One session has one `session_id` and a `sequence` that starts at 1 and
  increases by exactly one per event. Sequence is per recorder/session, not
  global.
- `event_id` values are unique within a session (and in practice globally).
- `timestamp_ms` never claims to be epoch time. Producers should use a
  monotonic clock (`time.perf_counter_ns()`); consumers compare timestamps only
  within the same session.
- A single frame may produce zero, one or several events. All events from one
  frame share the frame timestamp, but each gets a separate `event_id` and the
  next `sequence` value.
- Multiple hands emit independent events into the same session. `sequence`
  still increments once per event across all hands, and `handedness` identifies
  which hand produced each event when known.
- Predicted `end` events are intentionally ignored by the current evaluator.
  They remain part of the contract because consumers may need gesture duration.
- Confidence is the algorithm's own score. Do not treat it as a calibrated
  probability without a separate calibration step.

## Versioning and compatibility

Version 1 is **additive-only**:

- New optional fields may be added in a minor revision (`1.1`, ...).
- Existing fields are never renamed, removed or given a different meaning.
- New required fields require a new major version.
- Consumers must ignore unknown fields. The reference decoder does.

Two-hand support required no schema change: `handedness` was already an optional
v1 field, and `schema_version` stays `"1.0"`.

Rows written before the version field existed are read as legacy version
`0.x`. They have at least:

```json
{"session_id":"...","label":"fist","phase":"start","confidence":0.9,"timestamp_ms":1234}
```

A legacy row decodes with `schema_version="0.x"`, `event_id=""` and
`sequence=0`; it is not a valid v1 row for re-emission.

## Session lifecycle and transport

v1 is deliberately flat: there is no `session.start` or `session.end` envelope
and no network transport. `session_id` on every row is enough to group a
session, and `recorded_at` is enough to map it to wall time. Envelope or
WebSocket/HTTP transports are deferred until a non-file consumer needs them.

## SDK usage

```python
from gestureinterface.sdk import CallbackSink, GestureSession, JsonlSink

session = GestureSession(
    camera_index=0,
    session_id=None,
    num_hands=2,
    sinks=[
        JsonlSink("events.jsonl"),
        CallbackSink(lambda event: print(event.label, event.phase)),
    ],
)
processed = session.run(max_frames=300)
```

`num_hands` defaults to 2; an injected detector ignores it because it owns its
own detection configuration.

For an existing frame loop, call `process` directly:

```python
session = GestureSession(detector=my_detector, sinks=[JsonlSink("events.jsonl")])
for frame, timestamp_ms in frames:
    raw_events = session.process(frame, timestamp_ms)
```

`process` returns the pipeline's raw `GestureEvent` objects and emits the same
events as `WireEvent` objects to every sink. `JsonlSink` appends to its target
file, so a new path means a fresh capture while an existing path keeps earlier
sessions. `close()` (or the context manager) flushes and closes sinks and owned
capture/detector resources.

## Reference implementation

- `gestureinterface/contracts.py` — `WireEvent`, `SessionContext`,
  `encode_event`, `decode_event`.
- `gestureinterface/sdk.py` — `GestureSession`, `JsonlSink`, `CallbackSink`,
  `MultiSink`.
- `gestureinterface/recording.py` — `EventRecorder`, the demo-compatible
  single-file writer.
- `scripts/evaluate_events.py` — existing evaluator; it requires only
  `session_id`, `label` and `timestamp_ms` and ignores the extra v1 fields.
