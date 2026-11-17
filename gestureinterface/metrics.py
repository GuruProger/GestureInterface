"""Event-level acceptance metrics for recorded gesture events."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LabeledEvent:
    """One labelled event from a recording or from the running pipeline."""

    session_id: str
    label: str
    timestamp_ms: int
    phase: str = "instant"


@dataclass(frozen=True, slots=True)
class ClassCounts:
    """Per-label match counts used to derive precision and recall."""

    tp: int = 0
    fp: int = 0
    fn: int = 0


@dataclass(frozen=True, slots=True)
class ClassStats:
    """Support, precision and recall for one gesture label."""

    support: int
    precision: float
    recall: float


@dataclass(frozen=True, slots=True)
class MatchReport:
    """Outcome of matching predictions to ground truth events."""

    tp: int
    fp: int
    fn: int
    per_class: dict[str, ClassCounts]

    @property
    def true_positives(self) -> int:
        """Long-form alias for :attr:`tp`."""
        return self.tp

    @property
    def false_positives(self) -> int:
        """Long-form alias for :attr:`fp`."""
        return self.fp

    @property
    def false_negatives(self) -> int:
        """Long-form alias for :attr:`fn`."""
        return self.fn

    @property
    def accuracy(self) -> float:
        """TP / (TP + FP + FN), or 0.0 when there is nothing to score."""
        total = self.tp + self.fp + self.fn
        return self.tp / total if total else 0.0


def match_events(
    ground_truth: Iterable[LabeledEvent],
    predictions: Iterable[LabeledEvent],
    tolerance_ms: int = 500,
) -> MatchReport:
    """Match events one-to-one by label, session and nearest timestamp.

    Predicted ``end`` events are release markers, not activations, so they are ignored.
    Every remaining unmatched prediction is a false positive; every unmatched ground truth
    event is a false negative. Candidate pairs are visited smallest-time-difference first.
    """
    truth = list(ground_truth)
    predicted = [event for event in predictions if event.phase != "end"]

    candidates: list[tuple[int, int, int]] = []
    for truth_index, expected in enumerate(truth):
        for predicted_index, actual in enumerate(predicted):
            if expected.session_id != actual.session_id or expected.label != actual.label:
                continue
            delta = abs(expected.timestamp_ms - actual.timestamp_ms)
            if delta <= tolerance_ms:
                candidates.append((delta, truth_index, predicted_index))
    candidates.sort()

    matched_truth: set[int] = set()
    matched_predicted: set[int] = set()
    true_positives: dict[str, int] = defaultdict(int)
    for _, truth_index, predicted_index in candidates:
        if truth_index in matched_truth or predicted_index in matched_predicted:
            continue
        matched_truth.add(truth_index)
        matched_predicted.add(predicted_index)
        true_positives[truth[truth_index].label] += 1

    false_positives: dict[str, int] = defaultdict(int)
    for index, event in enumerate(predicted):
        if index not in matched_predicted:
            false_positives[event.label] += 1

    false_negatives: dict[str, int] = defaultdict(int)
    for index, event in enumerate(truth):
        if index not in matched_truth:
            false_negatives[event.label] += 1

    per_class: dict[str, ClassCounts] = {}
    for label in true_positives.keys() | false_positives.keys() | false_negatives.keys():
        per_class[label] = ClassCounts(
            true_positives[label], false_positives[label], false_negatives[label]
        )

    return MatchReport(
        len(matched_truth),
        sum(false_positives.values()),
        sum(false_negatives.values()),
        per_class,
    )


def per_class_report(report: MatchReport) -> dict[str, ClassStats]:
    """Derive support, precision and recall for every class present in ``report``."""
    stats: dict[str, ClassStats] = {}
    for label, counts in report.per_class.items():
        support = counts.tp + counts.fn
        predicted = counts.tp + counts.fp
        stats[label] = ClassStats(
            support=support,
            precision=counts.tp / predicted if predicted else 0.0,
            recall=counts.tp / support if support else 0.0,
        )
    return dict(sorted(stats.items()))


def false_activations_per_minute(false_positives: int, duration_ms: int) -> float:
    """Rate of spurious activations per minute, or 0.0 for a non-positive duration."""
    if duration_ms <= 0:
        return 0.0
    return false_positives * 60_000 / duration_ms


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% (by default) Wilson score interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)

    proportion = min(1.0, max(0.0, successes / total))
    z_squared = z * z
    denominator = 1.0 + z_squared / total
    centre = (proportion + z_squared / (2 * total)) / denominator
    margin = (z / denominator) * math.sqrt(
        proportion * (1.0 - proportion) / total + z_squared / (4.0 * total * total)
    )
    low = max(0.0, centre - margin)
    high = min(1.0, centre + margin)
    if successes <= 0:
        low = 0.0
    if successes >= total:
        high = 1.0
    return (low, high)


def percentiles(values_ms: Iterable[float], qs: Iterable[int] = (50, 95, 99)) -> dict[int, float]:
    """Linear-interpolated percentiles; empty input yields zero for every quantile."""
    values = sorted(values_ms)
    if not values:
        return {int(q): 0.0 for q in qs}

    last = len(values) - 1
    result: dict[int, float] = {}
    for q in qs:
        position = (q / 100.0) * last
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            result[int(q)] = float(values[lower])
        else:
            fraction = position - lower
            result[int(q)] = float(values[lower] + (values[upper] - values[lower]) * fraction)
    return result
