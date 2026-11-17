import dataclasses

import pytest

from gestureinterface.events import GestureEvent
from gestureinterface.gesture_engine import GestureEngine
from gestureinterface.types import HandResult, Landmark


def _hand(gesture: str, score: float = 0.9) -> HandResult:
    return HandResult(
        landmarks=[Landmark(0.5, 0.5, 0.0)] * 21,
        handedness="Right",
        timestamp_ms=0,
        gesture=gesture,
        gesture_score=score,
    )


def _feedback(engine: GestureEngine, hand: HandResult | None, count: int, step: int = 10):
    """Feed ``hand`` repeatedly and collect all emitted events."""
    events = []
    for index in range(count):
        events.extend(engine.update(hand, timestamp_ms=index * step))
    return events


def test_gesture_event_is_frozen_slots_dataclass():
    event = GestureEvent("fist", 0.75, 123, "start")

    assert (event.label, event.confidence, event.timestamp_ms, event.phase) == (
        "fist",
        0.75,
        123,
        "start",
    )
    assert dataclasses.is_dataclass(event)
    assert "__slots__" in GestureEvent.__dict__
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.label = "palm"


def test_engine_defaults_and_active_label():
    engine = GestureEngine()

    assert engine.active == "unknown"
    assert engine.update(None, 0) == []
    assert engine.active == "unknown"


def test_start_requires_exactly_k_confirming_frames():
    engine = GestureEngine(confirm_frames=3, release_frames=3)

    assert _feedback(engine, _hand("fist"), 2) == []
    assert engine.active == "unknown"

    events = engine.update(_hand("fist"), timestamp_ms=20)

    assert len(events) == 1
    assert (events[0].label, events[0].phase, events[0].timestamp_ms) == ("fist", "start", 20)
    assert engine.active == "fist"


def test_identical_confirmed_frames_do_not_repeat_start():
    engine = GestureEngine(confirm_frames=3, release_frames=3)

    events = _feedback(engine, _hand("fist"), 8)

    assert [event.phase for event in events] == ["start"]


def test_start_confidence_is_mean_over_confirming_run():
    engine = GestureEngine(confirm_frames=3, release_frames=3)
    scores = [0.7, 0.8, 0.9]

    events = [
        engine.update(_hand("fist", score), timestamp_ms=index * 10)
        for index, score in enumerate(scores)
    ]

    assert events[0] == events[1] == []
    assert events[2][0].confidence == pytest.approx(0.8)


def test_jitter_does_not_start_before_k_consecutive_frames():
    engine = GestureEngine(confirm_frames=3, release_frames=3)

    events = _feedback(engine, _hand("fist"), 1)
    events += _feedback(engine, _hand("palm"), 1)
    events += _feedback(engine, _hand("fist"), 1)
    events += _feedback(engine, _hand("palm"), 1)

    assert events == []
    assert engine.active == "unknown"


def test_release_after_m_missing_frames_emits_one_end():
    engine = GestureEngine(confirm_frames=3, release_frames=3)

    _feedback(engine, _hand("fist"), 3)
    events = _feedback(engine, None, 5)

    assert [event.phase for event in events] == ["end"]
    assert events[0].label == "fist"
    assert engine.active == "unknown"


def test_release_before_m_missing_frames_emits_nothing():
    engine = GestureEngine(confirm_frames=3, release_frames=3)

    _feedback(engine, _hand("fist"), 3)

    assert _feedback(engine, None, 2) == []
    assert engine.active == "fist"


def test_direct_switch_emits_end_and_start_in_one_update():
    engine = GestureEngine(confirm_frames=3, release_frames=3)

    _feedback(engine, _hand("fist"), 3)
    events = _feedback(engine, _hand("palm"), 3)

    assert [(event.label, event.phase) for event in events] == [
        ("fist", "end"),
        ("palm", "start"),
    ]
    assert engine.active == "palm"


def test_low_score_never_starts():
    engine = GestureEngine(confirm_frames=3, release_frames=3)

    assert _feedback(engine, _hand("fist", 0.59), 10) == []
    assert engine.active == "unknown"


def test_no_hand_produces_no_events():
    engine = GestureEngine(confirm_frames=3, release_frames=3)

    assert _feedback(engine, None, 20) == []
    assert engine.active == "unknown"
