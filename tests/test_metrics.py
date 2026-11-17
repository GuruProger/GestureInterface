"""Acceptance metrics for recorded gesture events."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from gestureinterface.metrics import (
    LabeledEvent,
    false_activations_per_minute,
    match_events,
    per_class_report,
    percentiles,
    wilson_interval,
)
from scripts.benchmark_pipeline import collect_timings, format_summary
from scripts.evaluate_events import render_report


def _event(label: str, timestamp_ms: int, session: str = "s1", phase: str = "instant"):
    return LabeledEvent(session_id=session, label=label, timestamp_ms=timestamp_ms, phase=phase)


def test_labeled_event_defaults_to_instant_and_is_frozen():
    event = LabeledEvent("s1", "fist", 100)

    assert event.phase == "instant"
    assert dataclasses.is_dataclass(event)
    assert "__slots__" in LabeledEvent.__dict__
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.label = "palm"


def test_perfect_match_gives_full_accuracy():
    ground_truth = [_event("fist", 100), _event("swipe_right", 300)]

    report = match_events(ground_truth, [_event("fist", 120), _event("swipe_right", 280)])

    assert (report.true_positives, report.false_positives, report.false_negatives) == (2, 0, 0)
    assert report.accuracy == pytest.approx(1.0)


def test_wrong_label_counts_false_positive_and_false_negative():
    report = match_events([_event("fist", 100)], [_event("palm", 100)])

    assert (report.true_positives, report.false_positives, report.false_negatives) == (0, 1, 1)
    assert report.accuracy == pytest.approx(0.0)


def test_event_outside_tolerance_is_unmatched():
    report = match_events([_event("fist", 100)], [_event("fist", 1000)], tolerance_ms=500)

    assert (report.true_positives, report.false_positives, report.false_negatives) == (0, 1, 1)


def test_one_to_one_match_prevents_two_predictions_consuming_one_ground_truth():
    report = match_events([_event("fist", 100)], [_event("fist", 100), _event("fist", 110)])

    assert (report.true_positives, report.false_positives, report.false_negatives) == (1, 1, 0)


def test_predicted_end_events_are_ignored_but_ground_truth_is_not_consumed():
    ends = [_event("fist", 100, phase="end")]
    report = match_events([_event("fist", 100)], ends)

    assert (report.true_positives, report.false_positives, report.false_negatives) == (0, 0, 1)

    starts = [_event("fist", 100, phase="end"), _event("fist", 100, phase="start")]
    report = match_events([_event("fist", 100)], starts)

    assert (report.true_positives, report.false_positives, report.false_negatives) == (1, 0, 0)


def test_sessions_must_match():
    report = match_events([_event("fist", 100, session="a")], [_event("fist", 100, session="b")])

    assert (report.true_positives, report.false_positives, report.false_negatives) == (0, 1, 1)


def test_greedy_match_uses_the_smallest_absolute_time_difference():
    ground_truth = [_event("fist", 100), _event("fist", 200)]
    predictions = [_event("fist", 190), _event("fist", 110)]

    report = match_events(ground_truth, predictions, tolerance_ms=20)

    assert (report.true_positives, report.false_positives, report.false_negatives) == (2, 0, 0)


def test_empty_report_accuracy_is_zero():
    report = match_events([], [])

    assert report.accuracy == 0.0


def test_wilson_interval_for_255_of_300():
    low, high = wilson_interval(255, 300)

    assert low == pytest.approx(0.805, abs=0.001)
    assert high == pytest.approx(0.886, abs=0.001)


def test_wilson_interval_clamps_to_unit_interval():
    assert wilson_interval(0, 100) == (0.0, pytest.approx(0.037, abs=0.001))
    low, high = wilson_interval(100, 100)
    assert low == pytest.approx(0.963, abs=0.001)
    assert high == 1.0


def test_per_class_report_support_precision_and_recall():
    ground_truth = [
        _event("fist", 100),
        _event("fist", 500),
        _event("palm", 200),
        _event("palm", 300),
    ]
    predictions = [
        _event("fist", 105),
        _event("palm", 200),
        _event("palm", 320),
        _event("victory", 250),
    ]

    classes = per_class_report(match_events(ground_truth, predictions))

    assert set(classes) == {"fist", "palm", "victory"}
    assert (classes["fist"].support, classes["fist"].precision, classes["fist"].recall) == (
        2,
        pytest.approx(1.0),
        pytest.approx(0.5),
    )
    assert (classes["palm"].support, classes["palm"].precision, classes["palm"].recall) == (
        2,
        pytest.approx(1.0),
        pytest.approx(1.0),
    )
    assert classes["victory"].support == 0
    assert classes["victory"].precision == 0.0
    assert classes["victory"].recall == 0.0


def test_false_activations_per_minute():
    assert false_activations_per_minute(3, 30_000) == pytest.approx(6.0)
    assert false_activations_per_minute(3, 0) == 0.0


def test_percentiles_use_linear_interpolation():
    result = percentiles([0.0, 10.0, 20.0, 30.0], qs=(0, 25, 50, 100))

    assert result == {0: 0.0, 25: 7.5, 50: 15.0, 100: 30.0}


def test_percentiles_of_empty_input_are_zero():
    assert percentiles([], qs=(50, 95, 99)) == {50: 0.0, 95: 0.0, 99: 0.0}


def test_render_report_includes_accuracy_ci_and_false_counts():
    report = match_events([_event("fist", 100)], [_event("fist", 110)])

    text = render_report(report, duration_ms=10_000)

    assert "Accuracy: 100.0%" in text
    assert "95% Wilson CI" in text
    assert "False positives: 0" in text
    assert "False negatives: 0" in text
    assert "| fist | 1 | 1.000 | 1.000 |" in text


class _FakeSource:
    def __init__(self, frame_count: int) -> None:
        self._remaining = frame_count
        self.closed = False

    def read(self):
        if self._remaining <= 0:
            return None
        self._remaining -= 1
        return np.zeros((1, 1, 3), dtype=np.uint8)

    def close(self) -> None:
        self.closed = True


class _FakeDetector:
    def __init__(self) -> None:
        self.closed = False

    def detect(self, image):
        return []

    def close(self) -> None:
        self.closed = True


def test_collect_timings_and_format_summary():
    source = _FakeSource(3)
    detector = _FakeDetector()

    capture, process, total = collect_timings(source, detector, max_frames=10)

    assert len(capture) == len(process) == len(total) == 3
    assert all(value >= 0.0 for value in (*capture, *process, *total))
    summary = format_summary(capture, process, total)
    assert "capture: p50=" in summary
    assert "process: p50=" in summary
    assert "total: p50=" in summary
    assert "FPS:" in summary
