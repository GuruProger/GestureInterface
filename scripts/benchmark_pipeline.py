"""Measure camera capture and gesture pipeline latency over a live webcam."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gestureinterface.detector import HandDetector, MPGestureDetector  # noqa: E402
from gestureinterface.frame_source import CameraSource, FrameSource  # noqa: E402
from gestureinterface.metrics import percentiles  # noqa: E402
from gestureinterface.pipeline import GesturePipeline  # noqa: E402

_NS_PER_MS = 1_000_000


def collect_timings(
    source: FrameSource, detector: HandDetector, max_frames: int
) -> tuple[list[float], list[float], list[float]]:
    """Return capture, process and total frame times in milliseconds.

    The source and detector are always closed, even if a frame fails to process.
    """
    capture_ms: list[float] = []
    process_ms: list[float] = []
    total_ms: list[float] = []
    pipeline = GesturePipeline(detector)

    try:
        while len(total_ms) < max_frames:
            started_ns = time.perf_counter_ns()
            frame = source.read()
            after_read_ns = time.perf_counter_ns()
            if frame is None:
                break
            pipeline.process(frame, timestamp_ms=started_ns // _NS_PER_MS)
            finished_ns = time.perf_counter_ns()

            capture_ms.append((after_read_ns - started_ns) / _NS_PER_MS)
            process_ms.append((finished_ns - after_read_ns) / _NS_PER_MS)
            total_ms.append((finished_ns - started_ns) / _NS_PER_MS)
    finally:
        source.close()
        detector.close()

    return capture_ms, process_ms, total_ms


def format_summary(capture_ms: list[float], process_ms: list[float], total_ms: list[float]) -> str:
    """Render p50/p95/p99 for each stage plus the average FPS."""
    lines = []
    for name, values in (
        ("capture", capture_ms),
        ("process", process_ms),
        ("total", total_ms),
    ):
        stats = percentiles(values)
        lines.append(
            f"{name}: p50={stats[50]:.2f} ms, p95={stats[95]:.2f} ms, p99={stats[99]:.2f} ms"
        )

    total_ns = sum(total_ms) * _NS_PER_MS
    fps = len(total_ms) * 1_000_000_000 / total_ns if total_ns > 0 else 0.0
    lines.append(f"FPS: {fps:.1f} ({len(total_ms)} frames)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-frames", type=int, default=300, help="Frames to measure")
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera index")
    args = parser.parse_args(argv)

    detector = MPGestureDetector()
    try:
        source = CameraSource(camera_index=args.camera_index)
    except RuntimeError:
        detector.close()
        raise

    capture_ms, process_ms, total_ms = collect_timings(source, detector, args.max_frames)
    print(format_summary(capture_ms, process_ms, total_ms))


if __name__ == "__main__":
    main()
