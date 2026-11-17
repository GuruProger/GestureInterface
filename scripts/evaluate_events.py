"""Score recorded gesture events against labels and write a Markdown report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gestureinterface.metrics import (  # noqa: E402
    LabeledEvent,
    MatchReport,
    false_activations_per_minute,
    match_events,
    per_class_report,
    wilson_interval,
)


def load_events(path: Path) -> list[LabeledEvent]:
    """Read a JSONL file of ``{session_id, label, timestamp_ms, phase}`` rows."""
    events: list[LabeledEvent] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            events.append(
                LabeledEvent(
                    session_id=row["session_id"],
                    label=row["label"],
                    timestamp_ms=int(row["timestamp_ms"]),
                    phase=row.get("phase", "instant"),
                )
            )
    return events


def render_report(report: MatchReport, duration_ms: int = 0) -> str:
    """Render accuracy with a Wilson interval, class stats and false counts."""
    total = report.tp + report.fp + report.fn
    low, high = wilson_interval(report.tp, total)

    lines = [
        "# Gesture event evaluation",
        "",
        f"Accuracy: {report.accuracy:.1%}",
        f"95% Wilson CI: [{low:.3f}, {high:.3f}] (n={total})",
        f"False positives: {report.fp}",
        f"False negatives: {report.fn}",
    ]
    if duration_ms > 0:
        rate = false_activations_per_minute(report.fp, duration_ms)
        lines.append(f"False activations/min: {rate:.2f}")

    lines += [
        "",
        "| Class | Support | Precision | Recall |",
        "| --- | --- | --- | --- |",
    ]
    for label, stats in per_class_report(report).items():
        lines.append(f"| {label} | {stats.support} | {stats.precision:.3f} | {stats.recall:.3f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="Ground-truth JSONL file")
    parser.add_argument("--events", type=Path, required=True, help="Predicted events JSONL file")
    parser.add_argument("--report", type=Path, required=True, help="Output Markdown report")
    parser.add_argument(
        "--duration-ms",
        type=int,
        default=0,
        help="Recording duration for the false-activations rate (default: last timestamp)",
    )
    args = parser.parse_args(argv)

    ground_truth = load_events(args.labels)
    predictions = load_events(args.events)
    report = match_events(ground_truth, predictions)

    duration_ms = args.duration_ms
    if duration_ms <= 0:
        duration_ms = max(
            (event.timestamp_ms for event in (*ground_truth, *predictions)), default=0
        )

    text = render_report(report, duration_ms=duration_ms)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
