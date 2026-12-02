# GestureInterface

Stage 2: a live webcam pipeline that turns up to two hands into stable **gesture events**.
MediaPipe Gesture Recognizer returns landmarks and a canned gesture in a single inference;
`GestureEngine` smooths static labels with confirmation/release hysteresis and `SwipeDetector`
adds rule-based swipe events. `GesturePipeline` composes detection, event generation and
overlay drawing. Frames never leave the process — there is no network transport in this stage.

The window is a **selfie view**: frames are mirrored horizontally before detection and
display. The mirroring decision is made once, in `GesturePipeline.process`; nothing else
flips the frame. The physical mirroring test confirmed that the mirror inverts MediaPipe's
handedness, so `GesturePipeline` swaps `Left` and `Right` after detection by default. Pass
`--no-swap-handedness` to either demo to disable the swap.

## Gestures and labels

Static labels are normalized to snake_case:

| Raw MediaPipe category | Stable label |
| --- | --- |
| `Closed_Fist` | `fist` |
| `Open_Palm` | `palm` |
| `Pointing_Up` | `pointing_up` |
| `Thumb_Up` | `thumb_up` |
| `Thumb_Down` | `thumb_down` |
| `Victory` | `victory` |
| `ILoveYou` | `iloveyou` |

An absent hand, a low-confidence canned result or an unrecognized category becomes
`unknown`. Static gestures are confirmed for 5 consecutive frames at confidence >= 0.60
and released after 5 missing frames; the recognizer's own score threshold is 0.60.

Swipe labels are `swipe_left`, `swipe_right`, `swipe_up` and `swipe_down`. They are derived
from the palm trajectory (landmark 9) with these defaults:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `min_distance` | `0.10` | normalized net displacement from the buffer start |
| `max_window_ms` | `400` | samples older than this are dropped |
| `min_span_ms` | `80` | minimum time between first and last sample |
| `min_samples` | `4` | minimum buffered samples before a swipe can fire |
| `cooldown_ms` | `600` | suppression window after a fired swipe |
| `min_straightness` | `0.85` | net distance / path length; rejects arcs and returns |
| `max_jump` | `0.12` | absolute single-step discontinuity tolerated |
| `max_jump_speed` | `4.0` | extra discontinuity tolerance per elapsed second |
| `warmup_samples` | `4` | updates ignored at the start of a hand track |
| `settle_frames` | `2` | nearly still updates required before a trajectory starts |
| `settle_epsilon` | `0.015` | movement below this counts as still |
| `confirm_ms` | `250` | post-roll the hand must stay visible before a candidate is emitted |
| `confirm_grace_ms` | `150` | extra wait allowed when the hand drops out during the post-roll |
| `edge_margin` | `0.18` | border band a swipe may not start in and move away from |

A swipe fires once when the net displacement exceeds `min_distance`, the path is at least
`min_straightness` straight and the dominant axis is at least 1.5x the other axis; confidence
is `min(1.0, distance / (2 * min_distance))`. The window usually crosses `min_distance` in the
middle of the movement, so the event is emitted only after the post-roll below. In recorded
live runs a deliberate swipe displaced 0.10-0.21 while holding the palm still drifted at most
0.05, so the floor is set at 0.10. Five guards
keep the detector from inventing swipes out of ordinary behaviour:

- **Settled start** — a trajectory only begins after `settle_frames` nearly still updates, so
  a hand rising into the frame is not read as a long, straight, fast swipe.
- **Continuity** — a step larger than `max_jump + max_jump_speed * elapsed_seconds` is a
  detection discontinuity, not motion; it restarts the track. Tolerance grows with elapsed
  time so a genuinely fast swipe is never capped by the frame rate.
- **Pose gate** — a change of recognized static gesture (e.g. palm to `iloveyou`) moves the
  wrist; that clears the trajectory. Flicker to `unknown` does not.
- **Entry clearance** — a swipe whose window starts within `edge_margin` of the border it is
  moving away from is rejected as `entry`. While a hand is only partly inside the frame its
  palm centre jumps as landmarks appear, so entering from the bottom looked like a straight,
  fast upward swipe; the palm was at `y=0.84` when that false positive fired. Genuine
  gestures in the recorded runs started at least 0.21 from any border.
- **Post-roll** — a qualifying window is held for `confirm_ms` and emitted only if the palm is
  still visible. Removing the hand looks like a straight, fast, axis-aligned movement with
  normal speed, so no geometry threshold separates it from a deliberate swipe; the only
  reliable difference is that the hand then leaves the frame (measured: 52 ms after the
  window completed). If the palm is gone at the end of the post-roll, the candidate is
  discarded and nothing is emitted. A single dropped detection frame is tolerated for up to
  `confirm_grace_ms`. The hand may keep moving during the post-roll — the window fires before
  the swipe ends — and one swipe still produces at most one event.

Losing the hand, a timestamp regression or a fired swipe's cooldown also clears the buffer.
A discarded candidate does not arm the cooldown, so the next real swipe is not blocked.

## Two hands

`GesturePipeline` supports up to two hands at once. Each hand gets its own
`GestureEngine` and `SwipeDetector`, keyed by its lowercase handedness (`left`,
`right` or `unknown`), so gestures on one hand never advance or release state on
the other. If two detections report the same handedness in one frame, the second
and later get an internal `#2`, `#3`, ... suffix; emitted events always carry the
base `left`/`right`/`unknown` label. Every hand emits into the same event stream,
and each pipeline event carries its lowercase hand label (`left`, `right`, or
`unknown`).

## Events

Events are frozen dataclasses `{label, confidence, timestamp_ms, phase, handedness}`
with three phases; `handedness` is optional, and the pipeline sets it to `left`,
`right` or `unknown`:

- `start` — a static label became stable (after the confirmation run).
- `end` — the active static label was released (after the missing-frame run) or replaced by
  another confirmed label; in the latter case `end` and the new `start` arrive in one update.
- `instant` — a swipe was detected (no start/end pair); it is emitted after the post-roll
  confirmation, so it trails the motion by `confirm_ms`.

Repeated identical labels emit nothing, and no hand present for any length of time produces
no `end` unless a `start` happened first.

## Event contract

Recorded events use the flat, versioned v1 contract documented in
`docs/contracts/gesture-event-v1.md` and validated by
`docs/contracts/gesture-event-v1.schema.json`. Every new JSONL row contains:

```json
{
  "schema_version": "1.0",
  "event_id": "6f1c2a9e-7d4b-4f0e-9a51-2c8b7d1e3f40",
  "session_id": "20261201T014700Z-1a2b3c4d",
  "sequence": 1,
  "timestamp_ms": 123456,
  "label": "fist",
  "phase": "start",
  "confidence": 0.87,
  "recorded_at": "2026-12-01T01:47:00.000Z",
  "handedness": "right"
}
```

`sequence` starts at 1 and increases once per event; `event_id` is a UUID;
`timestamp_ms` is a monotonic session clock, not epoch time. Optional fields are
`recorded_at` (UTC wall-clock time), `handedness` and `source`. The five legacy
keys remain top-level, so `scripts/evaluate_events.py` can score new files
without changes. Files written before `schema_version` existed are read as
legacy `0.x` and do not have ids or sequences. Version 1 is additive-only:
consumers must ignore unknown fields, and fields are never renamed or removed.

## SDK

`gestureinterface/sdk.py` provides an in-process API for embedding the
pipeline and forwarding events to one or more sinks:

```python
from gestureinterface.sdk import CallbackSink, GestureSession, JsonlSink

session = GestureSession(
    camera_index=0,
    num_hands=2,
    sinks=[
        JsonlSink("events.jsonl"),
        CallbackSink(lambda event: print(event.label, event.phase)),
    ],
)
processed = session.run(max_frames=300)
```

For an existing frame loop, use `process` instead of `run`:

```python
session = GestureSession(detector=my_detector, sinks=[JsonlSink("events.jsonl")])
for frame, timestamp_ms in frames:
    raw_events = session.process(frame, timestamp_ms)
```

`process` returns the pipeline's `GestureEvent` objects and emits the same
events as `WireEvent` objects to every sink. `JsonlSink`, `CallbackSink` and
`MultiSink` are included; `JsonlSink` appends to the target file, so use a new
path for a fresh capture. `close()` (or the context manager) flushes files and
closes owned resources.

## Requirements

- Python >= 3.14, [uv](https://docs.astral.sh/uv/)
- A webcam (OpenCV camera index 0 by default)

## Quickstart

```bash
uv sync
uv run python -m gestureinterface.model_download   # downloads models/gesture_recognizer.task (~8 MB)
uv run python -m gestureinterface                  # press q or ESC to quit
```

Headless smoke test (no window):

```bash
uv run python -m gestureinterface --no-display --max-frames 120
```

The CLI accepts `--camera-index`, `--model`, `--max-frames`, `--max-hands` (default 2) and
`--no-display`, plus the swipe tuning flags `--swipe-min-distance` and `--swipe-debug`,
`--swap-handedness` / `--no-swap-handedness` (enabled by default; see the selfie-view note
above), and `--events-out` / `--session-id` to record events.

Passing `--events-out events.jsonl` writes one compact v1 JSON object per event with the
required keys `schema_version`, `event_id`, `session_id`, `sequence`, `timestamp_ms`,
`label`, `phase` and `confidence`, plus `recorded_at`. The generated id (or the
`--session-id` value) is repeated on every row. The file can be scored directly with
`uv run python scripts/evaluate_events.py --events events.jsonl ...`; the evaluator
requires only `session_id`, `label` and `timestamp_ms` and ignores the new fields.
Every event is printed to stdout as `event: <label> (<phase>, <conf>) hand=<hand> t=<ms>`
(the `hand=<hand>` part is omitted only when an event carries no handedness; pipeline events
always carry it) whether or not the window is shown; a headless run also ends with the
frame/FPS summary. With `--swipe-debug` each new swipe window prints one line:

```
swipe-debug: dir=swipe_right dx=+0.190 dy=-0.020 dist=0.190 path=0.220 straight=0.861
  speed=0.52 tail=1.27 span=368 samples=12 start=(0.31,0.52) end=(0.50,0.51) rejected=fired
  t=184250 pose=palm hand=right
```

`dir` is the direction that fired (`none` for a rejected window), `speed`/`tail` are the net
displacement per second over the whole window and over its last three samples, and
`start`/`end` are the normalized window endpoints. Note that speed, tail speed and the
endpoints do not separate a deliberate swipe from a hand being removed: the exit motion is
straight and fast, and it can start and end in the middle of the frame when the hand drops
below the visible area. `pose` is the raw static-gesture label seen in that frame, and `t` is
the timestamp of the frame the window state was observed.

Rejection reasons also include `rejected=entry` when the window started at the border it
moves away from. For a candidate window, `rejected=postroll` while the hand is being
watched for `confirm_ms`, `rejected=exit` when it vanished and the candidate was discarded, and
`rejected=cooldown` for the 600 ms after a real fire (which also shows whether the palm stays
in the frame). `swipe-debug: hand-lost t=<ms> hand=<hand>` / `hand-found t=<ms> hand=<hand>`
mark a hand leaving and re-entering. Unchanged windows are not repeated, so one physical
action produces one line per new frame of motion rather than a stale line every frame.

## Demo app

`gestureinterface/demo_app.py` is a Stage-4 presentation demo. It opens one window with the
annotated camera feed on the left and a generated slide deck on the right; gestures control the
deck. The diagnostic demo above is unchanged.

```bash
uv run python -m gestureinterface.demo_app   # press q or ESC to quit
```

Gesture mapping:

| Gesture | Effect |
| --- | --- |
| `swipe_left` (instant) | next slide (only while not zoomed) |
| `swipe_right` (instant) | previous slide (only while not zoomed) |
| `fist` (start) | magnify 2x: lock navigation, yellow border; the crop follows the palm |
| `iloveyou` (start) | lock the magnified view in place (green border) |
| `palm` (start) | reset: full slide, centered |

Slides wrap around in both directions: next from the last slide returns to the first and
previous from the first goes to the last. `swipe_up`, `swipe_down` and every other event are
ignored. A fist-held magnifier zooms 2x around the palm and follows it every frame; the
yellow border and `ZOOM` badge show the moving state. The `iloveyou` sign freezes the
crop at its current center, turns the border green and shows `LOCKED`; it survives the hand
leaving the frame and `iloveyou` ending. While magnified or locked, swipes do nothing. A fist
after a lock re-engages the moving magnifier (starting from the frozen center), and `palm`
(start) is the explicit reset back to the full slide. When the engine reports `fist` (end),
the moving magnifier stays on for a short grace period (500 ms), so an `iloveyou` (start)
arriving in the same batch or a few frames later still locks the retained center; if no lock
arrives, the zoom ends when the grace expires.

Headless smoke test (no window):

```bash
uv run python -m gestureinterface.demo_app --no-display --max-frames 120
```

It accepts `--camera-index`, `--model`, `--max-frames`, `--max-hands` (default 2),
`--no-display`, `--window-name`, `--swap-handedness` / `--no-swap-handedness` (enabled by
default), `--control-hand` (`left`, `right` or `both`; default `right`), and the same
`--events-out` / `--session-id` JSONL recording flags as the diagnostic demo. Every hand's
events are printed and recorded, but only the control hand drives the deck; the magnifier
follows the control hand's palm. Events are printed in the same
`event: <label> (<phase>, <conf>) hand=<hand> t=<ms>` form as the diagnostic demo, followed by
`demo: slide <n>/<count> zoom=<off|magnify|locked>` whenever the deck state changes.

## Camera

`CameraSource` opens the device through the V4L2 backend, forces MJPG and requests the
resolution/FPS. It deliberately leaves `CAP_PROP_BUFFERSIZE` at the driver default: on the
V4L2/OpenCV stack measured here, asking for a one-frame buffer drops capture from ~17 to
~8 FPS (120 ms per frame) without reducing latency, because the driver renegotiates the
stream. At startup the demo prints what the driver reports:

```
camera: index=0 backend=V4L2 640x480@30
```

That number is what the driver negotiated, not a measurement. The demo's exit summary
prints the FPS actually reached; `scripts/benchmark_pipeline.py` reports capture and
process percentiles separately.

If OpenCV could not open the V4L2 device it falls back to the default backend and prints a
warning, because the FFMPEG fallback buffers frames and makes the stream feel 0.5-1 s behind.

Use `--camera-index 0`. On a laptop with a single webcam the extra `/dev/videoN` nodes belong
to the same physical sensor (metadata/IR/second node); opening them usually succeeds through
FFMPEG and yields the delayed, buffered picture described in the warning.

Frame rate is dominated by the camera and its exposure, not by `GesturePipeline`: MediaPipe
takes ~25 ms per frame at 640x480 here. In low light auto-exposure lengthens the exposure and
the camera settles at ~17 FPS at every resolution; brighter, even lighting is the reliable
way back to 30 FPS. Forcing manual exposure can unlock 30 FPS but underexposes the image
unless the scene is bright, so it is not set by default.

## Evaluation

Two offline tools support acceptance measurement:

```bash
uv run python scripts/evaluate_events.py --labels labels.jsonl --events events.jsonl --report report.md
uv run python scripts/benchmark_pipeline.py --max-frames 300 --camera-index 0
```

`evaluate_events.py` reads JSONL rows of `{session_id, label, timestamp_ms, phase}` and
ignores the extra v1 fields (`schema_version`, `event_id`, `sequence`, `confidence`,
`recorded_at`). It matches predictions to ground truth one-to-one by label and session within
±500 ms (predicted `end` events are ignored), and writes overall accuracy with a 95% Wilson
interval, per-class
support/precision/recall and false-positive/false-negative counts to `report.md`.
`benchmark_pipeline.py` times capture, `GesturePipeline.process` and total frame time with
`perf_counter_ns` and prints p50/p95/p99 plus FPS.

Acceptance protocol (from `docs/research/2026-11-17-gesture-recognition-literature-review.md`):
12 classes (7 static, `unknown`, 4 swipes); split by session/subject, never by frame, so
sessions stay disjoint across train/validation/test; fix thresholds on validation and never
tune them on the held-out test. Record at least 300 held-out events (about 25 per class) and
require an event-level accuracy point estimate >= 80% (85% target so the Wilson interval's
lower bound also clears 80%). Report per-class precision/recall, false activations per minute
and latency p50/p95 alongside the raw JSONL log. Per-class conclusions at 200-250 events per
class require a larger, separate test set.

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Layout

- `gestureinterface/types.py` — `Landmark`, `HandResult`, gesture normalization and result conversion
- `gestureinterface/model_download.py` — atomic download of `gesture_recognizer.task`
- `gestureinterface/frame_source.py` — `CameraSource`, `StaticImageSource`
- `gestureinterface/detector.py` — `MPGestureDetector` (MediaPipe Tasks, VIDEO mode)
- `gestureinterface/events.py` — `GestureEvent` dataclass
- `gestureinterface/contracts.py` — versioned `WireEvent`, encoding, decoding and session ids
- `gestureinterface/recording.py` — JSONL event recorder with a session id
- `gestureinterface/sdk.py` — `GestureSession` and JSONL/callback/multi sinks
- `gestureinterface/gesture_engine.py` — static-label confirmation, hysteresis and `start`/`end`
- `gestureinterface/swipe.py` — rule-based swipe events
- `gestureinterface/pipeline.py` — mirroring, detection, event generation and overlay wiring
- `gestureinterface/overlay.py` — landmark skeleton and gesture/event text drawing
- `gestureinterface/demo.py` — FPS meter, frame loop, headless event printing and CLI
- `gestureinterface/slides.py` — generated slide deck and its gesture-driven state machine
- `gestureinterface/demo_app.py` — camera + slide deck demo and its CLI
- `gestureinterface/metrics.py` — event matching, accuracy, Wilson CI and latency percentiles
- `scripts/evaluate_events.py` — JSONL ground truth vs predictions → Markdown report
- `scripts/benchmark_pipeline.py` — capture/process/total latency benchmark
- `docs/contracts/` — gesture event contract v1 and its JSON Schema
