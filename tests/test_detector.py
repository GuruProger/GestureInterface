import numpy as np
import pytest

from gestureinterface import model_download
from gestureinterface.detector import MPPipelineDetector, _next_timestamp
from gestureinterface.model_download import (
    DEFAULT_MODEL_PATH,
    HAND_LANDMARKER_URL,
    MIN_MODEL_SIZE_BYTES,
    download_hand_landmarker_model,
)


def _write_sparse(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.truncate(size)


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


def test_missing_model_raises_with_hint(tmp_path):
    with pytest.raises(RuntimeError, match="gestureinterface.model_download"):
        MPPipelineDetector(model_path=tmp_path / "missing.task")


def test_truncated_model_file_raises_with_hint(tmp_path):
    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"tiny")

    with pytest.raises(RuntimeError, match="gestureinterface.model_download"):
        MPPipelineDetector(model_path=model)


def test_next_timestamp_is_strictly_monotonic():
    assert _next_timestamp(100) > 100
    assert _next_timestamp(10**15) > 10**15


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="model not downloaded")
def test_detect_on_blank_frame_returns_empty():
    detector = MPPipelineDetector()
    try:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        assert detector.detect(frame) == []
    finally:
        detector.close()
