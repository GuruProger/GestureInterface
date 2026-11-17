"""Download the MediaPipe model assets used by the pipeline."""

from __future__ import annotations

import urllib.request
from pathlib import Path

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
GESTURE_RECOGNIZER_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/1/gesture_recognizer.task"
)

DEFAULT_MODEL_PATH = Path("models/hand_landmarker.task")
DEFAULT_GESTURE_MODEL_PATH = Path("models/gesture_recognizer.task")

# The public assets are ~7.8 MB; anything smaller is an interrupted download.
MIN_MODEL_SIZE_BYTES = 1_000_000


def _is_valid_model(path: Path) -> bool:
    return path.is_file() and path.stat().st_size >= MIN_MODEL_SIZE_BYTES


def _download_asset(url: str, destination: Path, name: str) -> Path:
    """Ensure a complete model file exists, downloading it atomically when needed."""
    if _is_valid_model(destination):
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    try:
        urllib.request.urlretrieve(url, str(part))
        if not _is_valid_model(part):
            raise RuntimeError(
                f"Incomplete {name} download: {part} is empty or truncated. "
                "Retry `uv run python -m gestureinterface.model_download`."
            )
        part.replace(destination)
    finally:
        part.unlink(missing_ok=True)

    return destination


def download_hand_landmarker_model(destination: Path = DEFAULT_MODEL_PATH) -> Path:
    """Ensure a complete Hand Landmarker model file exists."""
    return _download_asset(HAND_LANDMARKER_URL, destination, "model")


def download_gesture_recognizer_model(destination: Path = DEFAULT_GESTURE_MODEL_PATH) -> Path:
    """Ensure a complete Gesture Recognizer model file exists."""
    return _download_asset(GESTURE_RECOGNIZER_URL, destination, "gesture model")


if __name__ == "__main__":
    model_path = download_gesture_recognizer_model()
    print(f"Model ready: {model_path}")
