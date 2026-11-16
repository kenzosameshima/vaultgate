"""Model weights are only used when their size and SHA-256 match the pinned manifest."""

import hashlib
import io
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import pytest

from vaultgate.errors import ConfigError, ModelUnavailableError
from vaultgate.model_store import ModelManifest, ModelSpec, ModelStore, download, load_manifest

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"
PAYLOAD = b"pretend these are onnx weights" * 100


def spec_for(payload: bytes, **overrides: object) -> ModelSpec:
    fields: dict[str, object] = {
        "id": "toy_model",
        "file": "toy.onnx",
        "url": "https://example.invalid/toy.onnx",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size": len(payload),
        "license": "MIT",
        "source": "unit test",
    }
    fields.update(overrides)
    return ModelSpec.model_validate(fields)


class RecordingOpener:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.calls: list[str] = []

    @contextmanager
    def __call__(self, url: str, timeout: float) -> Iterator[BinaryIO]:
        self.calls.append(url)
        yield io.BytesIO(self.payload)


def test_download_writes_a_verified_file(tmp_path: Path) -> None:
    opener = RecordingOpener(PAYLOAD)
    path = download(spec_for(PAYLOAD), tmp_path, opener=opener)
    assert path.read_bytes() == PAYLOAD
    assert opener.calls == ["https://example.invalid/toy.onnx"]
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "served",
    [b"tampered" + PAYLOAD[8:], PAYLOAD[:-1], PAYLOAD + b"extra"],
    ids=["hash", "short", "long"],
)
def test_download_that_fails_verification_leaves_nothing_behind(
    tmp_path: Path, served: bytes
) -> None:
    with pytest.raises(ModelUnavailableError, match="verification"):
        download(spec_for(PAYLOAD), tmp_path, opener=RecordingOpener(served))
    assert list(tmp_path.iterdir()) == []


def test_download_skips_a_file_that_is_already_valid(tmp_path: Path) -> None:
    (tmp_path / "toy.onnx").write_bytes(PAYLOAD)
    opener = RecordingOpener(b"unused")
    download(spec_for(PAYLOAD), tmp_path, opener=opener)
    assert opener.calls == []


def test_download_replaces_a_corrupted_file(tmp_path: Path) -> None:
    (tmp_path / "toy.onnx").write_bytes(b"corrupted")
    download(spec_for(PAYLOAD), tmp_path, opener=RecordingOpener(PAYLOAD))
    assert (tmp_path / "toy.onnx").read_bytes() == PAYLOAD


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("url", "http://example.invalid/toy.onnx"),
        ("sha256", "ABC"),
        ("size", 0),
        ("file", "../escape.onnx"),
    ],
)
def test_manifest_entries_are_validated(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        spec_for(PAYLOAD, **{field: value})


def test_store_returns_the_path_of_a_valid_model(tmp_path: Path) -> None:
    (tmp_path / "toy.onnx").write_bytes(PAYLOAD)
    store = ModelStore(ModelManifest(schema_version=1, models=[spec_for(PAYLOAD)]), tmp_path)
    assert store.path("toy_model") == tmp_path / "toy.onnx"


def test_store_refuses_a_missing_model_and_says_how_to_fetch_it(tmp_path: Path) -> None:
    store = ModelStore(ModelManifest(schema_version=1, models=[spec_for(PAYLOAD)]), tmp_path)
    with pytest.raises(ModelUnavailableError, match="fetch-models"):
        store.path("toy_model")


def test_store_refuses_a_tampered_model(tmp_path: Path) -> None:
    (tmp_path / "toy.onnx").write_bytes(PAYLOAD[:-4] + b"evil")
    store = ModelStore(ModelManifest(schema_version=1, models=[spec_for(PAYLOAD)]), tmp_path)
    with pytest.raises(ModelUnavailableError, match="integrity"):
        store.path("toy_model")


def test_store_rejects_unknown_model_ids(tmp_path: Path) -> None:
    store = ModelStore(ModelManifest(schema_version=1, models=[spec_for(PAYLOAD)]), tmp_path)
    with pytest.raises(ConfigError, match="unknown model"):
        store.path("nope")


def test_committed_manifest_pins_the_pipeline_models() -> None:
    manifest = load_manifest(REPO_CONFIG / "models.yaml")
    ids = {spec.id for spec in manifest.models}
    assert {"yunet_2023mar", "sface_2021dec"} <= ids
