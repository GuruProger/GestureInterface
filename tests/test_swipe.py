import pytest

from gestureinterface.events import GestureEvent
from gestureinterface.swipe import SwipeDetector

Palm = tuple[float, float]
PosedSample = tuple[int, Palm, str | None]

_WARMUP = 4


def _linear(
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


def _trajectory(
    start: Palm,
    end: Palm,
    *,
    count: int = 5,
    t0: int = 0,
    step: int = 20,
    warmup: int = _WARMUP,
    pose: str | None = None,
) -> list[PosedSample]:
    """Hold the palm still for warm-up, then move linearly from ``start`` to ``end``."""
    hold = [(t0 + index * step, start, pose) for index in range(warmup)]
    movement = [
        (timestamp, palm, pose)
        for timestamp, palm in _linear(start, end, count=count, t0=t0 + warmup * step, step=step)
    ]
    return hold + movement


def _detector(**kwargs) -> SwipeDetector:
    """Build a detector that reports a swipe on the frame that completes the window.

    Post-roll confirmation is exercised separately with the real default.
    """
    kwargs.setdefault("confirm_ms", 0)
    return SwipeDetector(**kwargs)


def _feed(detector: SwipeDetector, samples: list[PosedSample]) -> list[GestureEvent]:
    events: list[GestureEvent] = []
    for timestamp, palm, pose in samples:
        event = detector.update(palm, timestamp, pose)
        if event is not None:
            events.append(event)
    return events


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
    detector = _detector()

    events = _feed(detector, _trajectory(start, end))

    assert len(events) == 1
    assert (events[0].label, events[0].phase) == (label, "instant")
    assert events[0].timestamp_ms == 160
    assert events[0].confidence == pytest.approx(1.0)


def test_confidence_scales_with_distance():
    detector = _detector(min_distance=0.2)

    events = _feed(detector, _trajectory((0.2, 0.5), (0.45, 0.5)))

    assert len(events) == 1
    assert events[0].confidence == pytest.approx(0.25 / (2 * 0.2))


def test_confidence_is_capped_at_one():
    detector = _detector()

    events = _feed(detector, _trajectory((0.2, 0.5), (0.45, 0.5)))

    assert len(events) == 1
    assert events[0].confidence == pytest.approx(min(1.0, 0.25 / (2 * 0.10)))


def test_small_motion_emits_nothing():
    detector = _detector()

    assert _feed(detector, _trajectory((0.5, 0.5), (0.55, 0.5))) == []


def test_motion_just_over_the_distance_floor_fires():
    """Live runs produced intended swipes of 0.10-0.12, not the 0.15+ of early tests."""
    detector = _detector()

    events = _feed(detector, _trajectory((0.4, 0.5), (0.51, 0.5)))

    assert [event.label for event in events] == ["swipe_right"]


def test_motion_shorter_than_min_span_emits_nothing():
    detector = _detector()

    assert _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5), count=4, step=20)) == []


def test_large_jump_with_too_few_samples_emits_nothing():
    detector = _detector()

    assert _feed(detector, [(0, (0.2, 0.5), None), (100, (0.6, 0.5), None)]) == []


@pytest.mark.parametrize(
    ("end", "label"),
    [
        ((0.6, 0.4), "swipe_right"),
        ((0.3, 0.6), "swipe_down"),
    ],
)
def test_diagonal_resolves_to_dominant_axis(end, label):
    detector = _detector()

    events = _feed(detector, _trajectory((0.2, 0.2), end))

    assert [event.label for event in events] == [label]


def test_cooldown_suppresses_second_swipe_then_allows_it():
    detector = _detector()

    events = _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5)))
    events += _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5), t0=200))
    events += _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5), t0=800))

    # The first swipe fires at 160 and blocks the 280-360 attempt; the third one is
    # outside the 600 ms cooldown and fires as soon as its window is long enough.
    assert [event.timestamp_ms for event in events] == [160, 940]


def test_none_clears_the_buffer():
    detector = _detector()

    _feed(detector, [(0, (0.2, 0.5), None), (20, (0.3, 0.5), None)])
    assert detector.update(None, 30) is None
    events = _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5), t0=40))

    assert [event.label for event in events] == ["swipe_right"]


def test_timestamp_regression_clears_the_buffer():
    detector = _detector()

    _feed(detector, [(100, (0.2, 0.5), None), (120, (0.3, 0.5), None)])
    events = _feed(detector, [(50, (0.2, 0.5), None)])
    events += _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5), t0=50))

    assert [event.label for event in events] == ["swipe_right"]


def test_reset_clears_buffer_and_cooldown():
    detector = _detector()
    _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5)))
    assert detector.update((0.6, 0.5), 200) is None

    detector.reset()

    assert detector.last_diagnostics is None
    events = _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5), t0=200))
    assert [event.label for event in events] == ["swipe_right"]


def test_hand_entry_rise_emits_nothing_before_the_trajectory_starts():
    detector = _detector()
    rise = _linear((0.5, 0.95), (0.5, 0.30), count=8)

    events = _feed(detector, [(timestamp, palm, None) for timestamp, palm in rise])

    assert events == []
    # Entry motion never settles, so no trajectory is accumulated at all.
    assert detector.last_diagnostics is None


def test_arc_out_and_back_emits_nothing():
    detector = _detector()
    points = [
        (0.2, 0.5),
        (0.3, 0.5),
        (0.4, 0.5),
        (0.5, 0.5),
        (0.4, 0.5),
    ]
    samples: list[PosedSample] = [(index * 20, (0.2, 0.5), None) for index in range(_WARMUP)]
    samples += [(80 + index * 20, palm, None) for index, palm in enumerate(points)]

    events = _feed(detector, samples)

    assert events == []
    diagnostics = detector.last_diagnostics
    assert diagnostics is not None
    assert diagnostics.distance == pytest.approx(0.2)
    assert diagnostics.path_length == pytest.approx(0.4)
    assert diagnostics.straightness == pytest.approx(0.5)
    assert diagnostics.rejected == "straightness"


def test_pose_change_mid_trajectory_clears_the_buffer():
    detector = _detector()
    samples = _trajectory((0.2, 0.5), (0.6, 0.5))
    posed = [
        (timestamp, palm, "iloveyou" if timestamp >= 140 else "palm")
        for timestamp, palm, _ in samples
    ]

    assert _feed(detector, posed) == []


def test_pose_flicker_to_unknown_does_not_clear_the_buffer():
    detector = _detector()
    samples = _trajectory((0.2, 0.5), (0.6, 0.5))
    posed: list[PosedSample] = []
    for timestamp, palm, _ in samples:
        if timestamp == 120:
            pose = "unknown"
        elif timestamp == 140:
            pose = None
        else:
            pose = "palm"
        posed.append((timestamp, palm, pose))

    events = _feed(detector, posed)

    assert [event.label for event in events] == ["swipe_right"]
    assert events[0].timestamp_ms == 160


def test_glitch_jump_restarts_track_and_still_detects_later_motion():
    detector = _detector()
    start = (0.2, 0.5)
    glitched = (0.5, 0.5)
    samples: list[PosedSample] = [(index * 20, start, None) for index in range(_WARMUP)]
    samples.append((80, glitched, None))
    samples += [(100 + index * 20, glitched, None) for index in range(_WARMUP)]
    samples += [(180 + index * 20, (0.5 + 0.1 * (index + 1), 0.5), None) for index in range(4)]

    events = _feed(detector, samples)

    assert [event.label for event in events] == ["swipe_right"]
    assert events[0].timestamp_ms == 240


def test_diagnostics_reports_distance_rejection():
    detector = _detector()

    _feed(detector, _trajectory((0.2, 0.5), (0.3, 0.5)))

    diagnostics = detector.last_diagnostics
    assert diagnostics is not None
    assert diagnostics.samples == 5
    assert diagnostics.span_ms == 80
    assert diagnostics.distance == pytest.approx(0.1)
    assert diagnostics.path_length == pytest.approx(0.1)
    assert diagnostics.straightness == pytest.approx(1.0)
    assert diagnostics.rejected == "distance"


def test_fired_diagnostics_reports_direction_and_endpoints():
    detector = _detector()

    _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5)))

    diagnostics = detector.last_diagnostics
    assert diagnostics is not None
    assert diagnostics.label == "swipe_right"
    assert diagnostics.dx == pytest.approx(0.4)
    assert diagnostics.dy == pytest.approx(0.0)
    assert diagnostics.speed == pytest.approx(5.0)
    assert diagnostics.tail_speed == pytest.approx(5.0)
    assert diagnostics.start == pytest.approx((0.2, 0.5))
    assert diagnostics.end == pytest.approx((0.6, 0.5))
    assert diagnostics.pose is None
    assert diagnostics.timestamp_ms == 160


def test_diagnostics_carries_timestamp_and_raw_pose():
    detector = _detector()

    _feed(detector, _trajectory((0.2, 0.5), (0.3, 0.5), pose="palm"))

    diagnostics = detector.last_diagnostics
    assert diagnostics is not None
    assert diagnostics.timestamp_ms == 160
    assert diagnostics.pose == "palm"


def test_hand_present_tracks_palm_visibility():
    detector = _detector()
    assert detector.hand_present is False

    detector.update((0.2, 0.5), 0)
    assert detector.hand_present is True

    detector.update(None, 20)
    assert detector.hand_present is False


def test_diagnostics_clears_while_the_hand_is_absent():
    detector = _detector()
    _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5)))
    assert detector.last_diagnostics is not None

    detector.update(None, 200)

    # Otherwise the demo repeats the stale "fired" line for the whole absence.
    assert detector.last_diagnostics is None


def test_diagnostics_reports_cooldown_tracking():
    detector = _detector()
    _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5)))
    assert detector.last_diagnostics is not None

    detector.update((0.6, 0.5), 200)

    # The cooldown window still shows where the palm is, so a post-fire log
    # reveals whether the hand stays in frame or is already leaving.
    diagnostics = detector.last_diagnostics
    assert diagnostics is not None
    assert diagnostics.rejected == "cooldown"
    assert diagnostics.samples == 0
    assert diagnostics.start == pytest.approx((0.6, 0.5))
    assert diagnostics.timestamp_ms == 200


def test_diagnostics_clears_rejection_after_firing():
    detector = _detector()

    events = _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5)))

    assert len(events) == 1
    diagnostics = detector.last_diagnostics
    assert diagnostics is not None
    assert diagnostics.samples == 5
    assert diagnostics.span_ms == 80
    assert diagnostics.distance == pytest.approx(0.4)
    assert diagnostics.path_length == pytest.approx(0.4)
    assert diagnostics.straightness == pytest.approx(1.0)
    assert diagnostics.rejected is None


def test_hand_entry_from_bottom_edge_emits_nothing():
    detector = _detector()
    samples: list[PosedSample] = [
        (index * 33, (0.5, 0.95 - 0.4 * index / 12), "unknown") for index in range(13)
    ]

    assert _feed(detector, samples) == []
    assert detector.last_diagnostics is None


def test_hand_entry_from_right_edge_emits_nothing():
    detector = _detector()
    samples: list[PosedSample] = [
        (index * 33, (0.98 - 0.38 * index / 12, 0.5), "palm") for index in range(13)
    ]

    assert _feed(detector, samples) == []


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ((0.5, 0.84), (0.5, 0.66)),  # up, leaving the bottom border
        ((0.5, 0.16), (0.5, 0.34)),  # down, leaving the top border
        ((0.16, 0.5), (0.34, 0.5)),  # right, leaving the left border
        ((0.84, 0.5), (0.66, 0.5)),  # left, leaving the right border
    ],
)
def test_swipe_starting_at_the_border_it_leaves_is_rejected_as_entry(start, end):
    detector = _detector()

    assert _feed(detector, _trajectory(start, end, count=6)) == []
    diagnostics = detector.last_diagnostics
    assert diagnostics is not None
    assert (diagnostics.rejected, diagnostics.label) == ("entry", None)


def test_same_swipe_from_inside_the_frame_fires():
    detector = _detector()

    events = _feed(detector, _trajectory((0.5, 0.7), (0.5, 0.52), count=6))

    assert [event.label for event in events] == ["swipe_up"]


def test_edge_margin_can_be_disabled():
    detector = _detector(edge_margin=0.0)

    events = _feed(detector, _trajectory((0.5, 0.84), (0.5, 0.66), count=6))

    assert [event.label for event in events] == ["swipe_up"]


def test_swipe_immediately_after_hand_appears_is_ignored():
    detector = _detector()
    samples: list[PosedSample] = [
        (index * 33, (0.3 + 0.35 * index / 6, 0.5), None) for index in range(7)
    ]

    assert _feed(detector, samples) == []


def test_swipe_fires_after_two_still_samples():
    """Warm-up eats the first four holds, so the settled gate opens right after them."""
    detector = _detector()
    hold = [(index * 33, (0.3, 0.5), None) for index in range(_WARMUP)]
    movement = [(132 + index * 33, (0.3 + 0.1 * index, 0.5), None) for index in range(4)]

    events = _feed(detector, hold + movement)

    assert [event.label for event in events] == ["swipe_right"]
    assert events[0].timestamp_ms == 231

    # Without warm-up, the first still sample arms the gate and the trajectory starts
    # at the next one, so a five-sample motion is long enough to fire.
    unbuffered = _detector(warmup_samples=0)
    samples: list[PosedSample] = [(0, (0.3, 0.5), None), (33, (0.3, 0.5), None)]
    samples += [(66 + index * 33, (0.3 + 0.1 * index, 0.5), None) for index in range(5)]

    assert [event.label for event in _feed(unbuffered, samples)] == ["swipe_right"]


def test_settle_frames_and_epsilon_are_configurable():
    strict = _detector(settle_frames=5)
    samples: list[PosedSample] = [(0, (0.3, 0.5), None), (33, (0.3, 0.5), None)]
    samples += [(66 + index * 33, (0.3 + 0.1 * index, 0.5), None) for index in range(4)]

    assert _feed(strict, samples) == []
    assert strict.last_diagnostics is None

    # The same detector still fires once the palm has settled long enough.
    patient = _detector(settle_frames=5)
    settled: list[PosedSample] = [(index * 33, (0.3, 0.5), None) for index in range(8)]
    settled += [(264 + index * 33, (0.3 + 0.1 * index, 0.5), None) for index in range(4)]

    assert [event.label for event in _feed(patient, settled)] == ["swipe_right"]

    # A zero epsilon never counts consecutive samples as still.
    no_slack = _detector(settle_epsilon=0.0)

    assert _feed(no_slack, _trajectory((0.2, 0.5), (0.6, 0.5))) == []
    default_events = _feed(_detector(), _trajectory((0.2, 0.5), (0.6, 0.5)))
    assert [event.label for event in default_events] == ["swipe_right"]


def test_diagnostics_stay_none_until_the_trajectory_starts():
    detector = _detector()
    entry: list[PosedSample] = [
        (index * 33, (0.5, 0.95 - 0.4 * index / 12), "unknown") for index in range(13)
    ]

    assert _feed(detector, entry) == []
    assert detector.last_diagnostics is None

    settled = _detector()
    _feed(settled, [(index * 33, (0.5, 0.5), None) for index in range(6)])

    assert settled.last_diagnostics is not None


@pytest.mark.parametrize("step_ms", [33, 63])
def test_fast_swipe_is_not_mistaken_for_a_detection_jump(step_ms):
    """Speed must scale with elapsed time, not just with the absolute step size."""
    detector = _detector()
    hold = [(index * step_ms, (0.2, 0.5), None) for index in range(_WARMUP)]
    # 0.25 per frame is a quick deliberate swipe at a 63 ms cadence.
    movement = [
        ((_WARMUP + index) * step_ms, (0.2 + 0.25 * index, 0.5), None) for index in range(1, 5)
    ]

    assert [event.label for event in _feed(detector, hold + movement)] == ["swipe_right"]


def test_single_frame_teleport_is_still_rejected_as_a_jump():
    detector = _detector()
    hold = [(index * 33, (0.2, 0.5), None) for index in range(_WARMUP)]
    # A 0.6 jump far exceeds the time-scaled tolerance for a single 33 ms step.
    teleport = [(_WARMUP * 33, (0.8, 0.5), None)]

    assert _feed(detector, hold + teleport) == []
    assert detector.last_diagnostics is None


def _hold(t0: int, palm: Palm, count: int, step: int = 60) -> list[PosedSample]:
    return [(t0 + index * step, palm, None) for index in range(count)]


def test_swipe_is_emitted_only_after_the_postroll():
    detector = SwipeDetector()

    assert _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5))) == []
    diagnostics = detector.last_diagnostics
    assert diagnostics is not None
    assert (diagnostics.label, diagnostics.rejected) == ("swipe_right", "postroll")

    # The window completed at 160 ms; 250 ms of continued presence is required.
    assert _feed(detector, _hold(220, (0.6, 0.5), 4)) == []
    assert detector.last_diagnostics is not None
    assert detector.last_diagnostics.rejected == "postroll"

    events = _feed(detector, _hold(460, (0.6, 0.5), 1))

    assert [(event.label, event.phase, event.timestamp_ms) for event in events] == [
        ("swipe_right", "instant", 160)
    ]
    assert detector.last_diagnostics is not None
    assert detector.last_diagnostics.rejected is None


def test_hand_leaving_right_after_the_motion_discards_the_swipe():
    """The remove-your-hand artifact: a straight fast exit must not become a swipe."""
    detector = SwipeDetector()
    _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5)))

    assert detector.update(None, 220) is None
    assert detector.last_diagnostics is not None
    assert detector.last_diagnostics.rejected == "postroll"

    # Still inside the grace period, so the candidate is kept.
    assert detector.update(None, 520) is None
    assert detector.last_diagnostics.rejected == "postroll"

    assert detector.update(None, 580) is None
    diagnostics = detector.last_diagnostics
    assert diagnostics is not None
    assert diagnostics.rejected == "exit"
    assert diagnostics.label is None


def test_postroll_survives_a_single_dropped_frame():
    detector = SwipeDetector()
    _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5)))

    assert detector.update(None, 220) is None
    events = _feed(detector, _hold(280, (0.6, 0.5), 4))

    assert [event.label for event in events] == ["swipe_right"]


def test_swipe_that_finishes_after_the_threshold_is_emitted_once():
    """The window fires mid-swipe; the rest of the motion must not void it."""
    detector = SwipeDetector()

    samples = _trajectory((0.2, 0.5), (0.6, 0.5), count=9, step=40)
    events = _feed(detector, samples)
    events += _feed(detector, _hold(520, (0.6, 0.5), 2))

    assert [event.label for event in events] == ["swipe_right"]
    assert events[0].timestamp_ms < 520


def test_discarded_candidate_does_not_start_the_cooldown():
    detector = SwipeDetector(confirm_ms=100, confirm_grace_ms=0)
    _feed(detector, _trajectory((0.2, 0.5), (0.6, 0.5)))

    assert detector.update(None, 220) is None
    assert detector.update(None, 280) is None
    diagnostics = detector.last_diagnostics
    assert diagnostics is not None
    assert diagnostics.rejected == "exit"

    # A hand that comes back and swipes within 600 ms of the phantom must fire:
    # nothing was emitted, so no cooldown may be armed.
    samples: list[PosedSample] = [(300 + index * 20, (0.3, 0.5), None) for index in range(6)]
    samples += [(420 + index * 20, (0.38 + 0.08 * index, 0.5), None) for index in range(6)]
    samples += [(540 + index * 20, (0.78, 0.5), None) for index in range(4)]
    events = _feed(detector, samples)

    assert [event.label for event in events] == ["swipe_right"]
    assert events[0].timestamp_ms == 460


def test_clone_preserves_tuning_without_state():
    detector = SwipeDetector(min_distance=0.42)
    detector.update((0.1, 0.5), 0)

    clone = detector.clone()

    assert clone is not detector
    assert clone._min_distance == 0.42
    assert clone.hand_present is False
