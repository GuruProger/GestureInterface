"""Download the MediaPipe Hand Landmarker model asset."""

from __future__ import annotations

import urllib.request
from pathlib import Path

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

DEFAULT_MODEL_PATH = Path("models/hand_landmarker.task")

# The public asset is ~7.8 MB; anything smaller is an interrupted download.
MIN_MODEL_SIZE_BYTES = 1_000_000


def _is_valid_model(path: Path) -> bool:
    return path.is_file() and path.stat().st_size >= MIN_MODEL_SIZE_BYTES


def download_hand_landmarker_model(destination: Path = DEFAULT_MODEL_PATH) -> Path:
    """Ensure a complete model file exists, downloading it atomically when needed."""
    if _is_valid_model(destination):
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    try:
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(part))
        if not _is_valid_model(part):
            raise RuntimeError(
                f"Incomplete model download: {part} is empty or truncated. "
                "Retry `uv run python -m gestureinterface.model_download`."
            )
        part.replace(destination)
    finally:
        part.unlink(missing_ok=True)

    return destination


if __name__ == "__main__":
    model_path = download_hand_landmarker_model()
    print(f"Model ready: {model_path}")
