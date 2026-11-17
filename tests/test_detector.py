import numpy as np
import pytest

from gestureinterface import model_download
from gestureinterface.detector import MPGestureDetector, _next_timestamp
from gestureinterface.model_download import (
    DEFAULT_GESTURE_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    GESTURE_RECOGNIZER_URL,
    HAND_LANDMARKER_URL,
    MIN_MODEL_SIZE_BYTES,
    download_gesture_recognizer_model,
    download_hand_landmarker_model,
)


def _write_sparse(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.truncate(size)


def test_default_paths_point_at_expected_assets():
    assert DEFAULT_GESTURE_MODEL_PATH.as_posix() == "models/gesture_recognizer.task"
    assert DEFAULT_MODEL_PATH.as_posix() == "models/hand_landmarker.task"
    assert GESTURE_RECOGNIZER_URL.endswith("/gesture_recognizer/float16/1/gesture_recognizer.task")


def test_download_skips_when_model_exists(tmp_path, monkeypatch):
    model = tmp_path / "hand_landmarker.task"
    _write_sparse(model, MIN_MODEL_SIZE_BYTES)

    def fail(*args, **kwargs):
        raise AssertionError("urlretrieve must not be called when the model exists")

    monkeypatch.setattr(model_download.urllib.request, "urlretrieve", fail)

    assert download_hand_landmarker_model(model) == model


def test_download_fetches_model_when_missing(tmp_path, monkeypatch):
    calls = []

    def fake_retrieve(url, filename):
        calls.append((url, filename))
        _write_sparse(model_download.Path(filename), MIN_MODEL_SIZE_BYTES)

    monkeypatch.setattr(model_download.urllib.request, "urlretrieve", fake_retrieve)
    destination = tmp_path / "nested" / "hand_landmarker.task"

    result = download_hand_landmarker_model(destination)

    assert result == destination
    assert calls == [(HAND_LANDMARKER_URL, str(destination) + ".part")]
    assert destination.stat().st_size == MIN_MODEL_SIZE_BYTES
    assert not (tmp_path / "nested" / "hand_landmarker.task.part").exists()


def test_download_refetches_truncated_model_file(tmp_path, monkeypatch):
    model = tmp_path / "hand_landmarker.task"
    _write_sparse(model, 10)
    calls = []

    def fake_retrieve(url, filename):
        calls.append((url, filename))
        _write_sparse(model_download.Path(filename), MIN_MODEL_SIZE_BYTES)

    monkeypatch.setattr(model_download.urllib.request, "urlretrieve", fake_retrieve)

    download_hand_landmarker_model(model)

    assert calls == [(HAND_LANDMARKER_URL, str(model) + ".part")]


def test_download_rejects_incomplete_download(tmp_path, monkeypatch):
    def fake_retrieve(url, filename):
        _write_sparse(model_download.Path(filename), 10)

    monkeypatch.setattr(model_download.urllib.request, "urlretrieve", fake_retrieve)
    destination = tmp_path / "hand_landmarker.task"

    with pytest.raises(RuntimeError, match="Incomplete"):
        download_hand_landmarker_model(destination)

    assert not destination.exists()
    assert not (tmp_path / "hand_landmarker.task.part").exists()


def test_gesture_download_writes_via_part_and_rejects_truncation(tmp_path, monkeypatch):
    def truncated(url, filename):
        _write_sparse(model_download.Path(filename), 10)

    monkeypatch.setattr(model_download.urllib.request, "urlretrieve", truncated)
    destination = tmp_path / "gesture_recognizer.task"

    with pytest.raises(RuntimeError, match="Incomplete"):
        download_gesture_recognizer_model(destination)

    assert not destination.exists()
    assert not (tmp_path / "gesture_recognizer.task.part").exists()


def test_gesture_download_uses_part_file(tmp_path, monkeypatch):
    calls = []

    def fake_retrieve(url, filename):
        calls.append((url, filename))
        _write_sparse(model_download.Path(filename), MIN_MODEL_SIZE_BYTES)

    monkeypatch.setattr(model_download.urllib.request, "urlretrieve", fake_retrieve)
    destination = tmp_path / "nested" / "gesture_recognizer.task"

    assert download_gesture_recognizer_model(destination) == destination
    assert calls == [(GESTURE_RECOGNIZER_URL, str(destination) + ".part")]


def test_missing_model_raises_with_hint(tmp_path):
    with pytest.raises(RuntimeError, match="gestureinterface.model_download"):
        MPGestureDetector(model_path=tmp_path / "missing.task")


def test_truncated_model_file_raises_with_hint(tmp_path):
    model = tmp_path / "gesture_recognizer.task"
    model.write_bytes(b"tiny")

    with pytest.raises(RuntimeError, match="gestureinterface.model_download"):
        MPGestureDetector(model_path=model)


def test_next_timestamp_is_strictly_monotonic():
    assert _next_timestamp(100) > 100
    assert _next_timestamp(10**15) > 10**15


@pytest.mark.skipif(
    not DEFAULT_GESTURE_MODEL_PATH.is_file()
    or DEFAULT_GESTURE_MODEL_PATH.stat().st_size < MIN_MODEL_SIZE_BYTES,
    reason=(
        "gesture_recognizer.task not downloaded "
        "(run `uv run python -m gestureinterface.model_download`)"
    ),
)
def test_detect_on_blank_frame_returns_empty():
    detector = MPGestureDetector()
    try:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        assert detector.detect(frame) == []
    finally:
        detector.close()
