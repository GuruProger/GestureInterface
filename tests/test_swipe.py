import pytest

from gestureinterface.events import GestureEvent
from gestureinterface.swipe import SwipeDetector

Palm = tuple[float, float]


def _trajectory(
    start: Palm, end: Palm, *, count: int = 5, t0: int = 0, step: int = 20
) -> list[tuple[int, Palm]]:
    return [
        (
            t0 + index * step,
            (
                start[0] + (end[0] - start[0]) * index / (count - 1),
                start[1] + (end[1] - start[1]) * index / (count - 1),
            ),
        )
        for index in range(count)
    ]


def _feed(detector: SwipeDetector, samples: list[tuple[int, Palm]]) -> list[GestureEvent]:
    return [
        event
        for timestamp, palm in samples
        if (event := detector.update(palm, timestamp)) is not None
    ]


@pytest.mark.parametrize(
    ("start", "end", "label"),
    [
        ((0.2, 0.5), (0.6, 0.5), "swipe_right"),
        ((0.6, 0.5), (0.2, 0.5), "swipe_left"),
        ((0.5, 0.7), (0.5, 0.3), "swipe_up"),
        ((0.5, 0.3), (0.5, 0.7), "swipe_down"),
    ],
)
def test_four_directions_emit_matching_instant_event_once(start, end, label):
    detector = SwipeDetector()

    events = _feed(detector, _trajectory(start, end))

    assert len(events) == 1
    assert (events[0].label, events[0].phase) == (label, "instant")
    assert events[0].timestamp_ms == 80
    assert events[0].confidence == pytest.approx(1.0)


def test_confidence_scales_with_distance():
    detector = SwipeDetector()

    events = _feed(detector, _trajectory((0.2, 0.5), (0.45, 0.5)))

    assert len(events) == 1
    assert events[0].confidence == pytest.approx(0.25 / (2 * 0.18))


def test_small_motion_emits_nothing():
    detector = SwipeDetector()

    assert _feed(detector, _trajectory((0.5, 0.5), (0.55, 0.5))) == []


def test_motion_shorter_than_min_span_emits_nothing():
    detector = SwipeDetector()

    assert _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5), count=4, step=10)) == []


def test_large_jump_with_too_few_samples_emits_nothing():
    detector = SwipeDetector()

    assert _feed(detector, [(0, (0.2, 0.5)), (100, (0.6, 0.5))]) == []


@pytest.mark.parametrize(
    ("end", "label"),
    [
        ((0.6, 0.4), "swipe_right"),
        ((0.3, 0.6), "swipe_down"),
    ],
)
def test_diagonal_resolves_to_dominant_axis(end, label):
    detector = SwipeDetector()

    events = _feed(detector, _trajectory((0.2, 0.2), end))

    assert [event.label for event in events] == [label]


def test_cooldown_suppresses_second_swipe_then_allows_it():
    detector = SwipeDetector()

    events = _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5)))
    events += _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5), t0=100))
    events += _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5), t0=700))

    assert [event.timestamp_ms for event in events] == [80, 780]


def test_none_clears_the_buffer():
    detector = SwipeDetector()

    _feed(detector, [(0, (0.2, 0.5)), (20, (0.3, 0.5))])
    assert detector.update(None, 30) is None
    events = _feed(
        detector,
        _trajectory((0.2, 0.5), (0.6, 0.5), t0=40),
    )

    assert [event.label for event in events] == ["swipe_right"]


def test_timestamp_regression_clears_the_buffer():
    detector = SwipeDetector()

    _feed(detector, [(100, (0.2, 0.5)), (120, (0.3, 0.5))])
    events = _feed(detector, [(50, (0.2, 0.5))])
    events += _feed(
        detector,
        _trajectory((0.2, 0.5), (0.6, 0.5), t0=50, step=20),
    )

    assert [event.label for event in events] == ["swipe_right"]


def test_reset_clears_buffer_and_cooldown():
    detector = SwipeDetector()
    _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5)))
    assert detector.update((0.6, 0.5), 100) is None

    detector.reset()

    events = _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5), t0=100))
    assert [event.label for event in events] == ["swipe_right"]
