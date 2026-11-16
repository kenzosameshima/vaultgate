"""Pinned model weights (``config/models.yaml``), verified on download and on every load.

Weights are never committed. ``download`` fetches them over HTTPS, checks size
and SHA-256 before moving them into place, and ``ModelStore.path`` re-checks
both before any component loads a file, so a swapped model in ``data/models``
is refused instead of silently trusted.
"""

import hashlib
import urllib.request
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import BinaryIO, Literal, Self

from pydantic import Field, model_validator

from vaultgate.configfile import StrictModel, load_model
from vaultgate.errors import ConfigError, ModelUnavailableError

DOWNLOAD_TIMEOUT_S = 60.0
CHUNK_BYTES = 1 << 16


class ModelSpec(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    # Plain file name inside the models directory; no paths.
    file: str = Field(pattern=r"^[A-Za-z0-9._-]+$")
    url: str = Field(pattern=r"^https://")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size: int = Field(gt=0)
    license: str = Field(min_length=1)
    source: str = Field(min_length=1)


class ModelManifest(StrictModel):
    schema_version: Literal[1]
    models: list[ModelSpec]

    @model_validator(mode="after")
    def _check_unique(self) -> Self:
        for attribute in ("id", "file"):
            values = [getattr(spec, attribute) for spec in self.models]
            duplicates = {value for value in values if values.count(value) > 1}
            if duplicates:
                raise ValueError(f"duplicate model {attribute}: {', '.join(sorted(duplicates))}")
        return self

    def spec(self, model_id: str) -> ModelSpec:
        for spec in self.models:
            if spec.id == model_id:
                return spec
        raise ConfigError(f"unknown model {model_id!r}")


def load_manifest(path: Path) -> ModelManifest:
    return load_model(path, ModelManifest)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _is_valid(path: Path, spec: ModelSpec) -> bool:
    return path.is_file() and path.stat().st_size == spec.size and sha256_of(path) == spec.sha256


class ModelStore:
    """Resolves model ids to verified files under ``models_dir``."""

    def __init__(self, manifest: ModelManifest, models_dir: Path) -> None:
        self._manifest = manifest
        self._dir = models_dir
        # (size, mtime) of files already verified in this process.
        self._verified: dict[Path, tuple[int, int]] = {}

    def spec(self, model_id: str) -> ModelSpec:
        return self._manifest.spec(model_id)

    def path(self, model_id: str) -> Path:
        spec = self._manifest.spec(model_id)
        path = self._dir / spec.file
        if not path.is_file():
            raise ModelUnavailableError(
                f"model {model_id} is missing at {path}; run `uv run tasks.py fetch-models`"
            )
        stat = path.stat()
        if self._verified.get(path) != (stat.st_size, stat.st_mtime_ns):
            if not _is_valid(path, spec):
                raise ModelUnavailableError(
                    f"model {model_id} at {path} fails its integrity check (size or SHA-256); "
                    "delete it and run `uv run tasks.py fetch-models`"
                )
            self._verified[path] = (stat.st_size, stat.st_mtime_ns)
        return path


type Opener = Callable[[str, float], AbstractContextManager[BinaryIO]]


def https_opener(url: str, timeout: float) -> AbstractContextManager[BinaryIO]:
    if not url.startswith("https://"):
        raise ValueError(f"refusing to download over a non-HTTPS URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "vaultgate-fetch-models"})  # noqa: S310 - HTTPS enforced above
    response: AbstractContextManager[BinaryIO] = urllib.request.urlopen(request, timeout=timeout)  # noqa: S310
    return response


def download(spec: ModelSpec, models_dir: Path, *, opener: Opener = https_opener) -> Path:
    """Fetch ``spec`` into ``models_dir`` unless a valid copy is already there."""
    target = models_dir / spec.file
    if target.exists() and _is_valid(target, spec):
        return target
    models_dir.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    received = 0
    try:
        with opener(spec.url, DOWNLOAD_TIMEOUT_S) as response, partial.open("wb") as out:
            while chunk := response.read(CHUNK_BYTES):
                received += len(chunk)
                if received > spec.size:
                    break
                digest.update(chunk)
                out.write(chunk)
        if received != spec.size or digest.hexdigest() != spec.sha256:
            raise ModelUnavailableError(
                f"download of {spec.id} failed verification "
                f"(got {received} bytes, expected {spec.size} with the pinned SHA-256)"
            )
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target
