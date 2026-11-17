"""Evaluation datasets: pinned downloads, safe extraction and the LFW View 2 pairs.

LFW's ``pairs.txt`` holds ten folds; each fold lists 300 matched pairs
(``name n1 n2``) followed by 300 mismatched pairs (``name1 n1 name2 n2``).
Image paths are returned relative to the extraction directory, where the
archive unpacks into ``lfw/<name>/<name>_<nnnn>.jpg``.
"""

import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator

from vaultgate.configfile import StrictModel, load_model
from vaultgate.errors import ConfigError
from vaultgate.model_store import ModelSpec, download

MATCHED_FIELDS = 3
MISMATCHED_FIELDS = 4
HEADER_FIELDS = 2


class DatasetManifest(StrictModel):
    """``config/datasets.yaml``: the same pinned-download entries as the model manifest."""

    schema_version: Literal[1]
    datasets: list[ModelSpec]

    @model_validator(mode="after")
    def _check_unique(self) -> Self:
        ids = [spec.id for spec in self.datasets]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate dataset id")
        return self

    def spec(self, dataset_id: str) -> ModelSpec:
        for spec in self.datasets:
            if spec.id == dataset_id:
                return spec
        raise ConfigError(f"unknown dataset {dataset_id!r}")


def load_datasets(path: Path) -> DatasetManifest:
    return load_model(path, DatasetManifest)


@dataclass(frozen=True)
class Pair:
    left: str
    right: str
    genuine: bool
    fold: int


def _image(name: str, number: str) -> str:
    return f"lfw/{name}/{name}_{int(number):04d}.jpg"


def parse_pairs(text: str) -> list[Pair]:
    rows = [line.split() for line in text.splitlines() if line.strip()]
    try:
        folds, per_fold = (int(value) for value in rows[0])
    except (IndexError, ValueError) as exc:
        raise ValueError("pairs file: expected a header with the fold count and size") from exc
    if len(rows) != 1 + folds * 2 * per_fold:
        raise ValueError(
            f"pairs file: expected {folds * 2 * per_fold} pairs, found {len(rows) - 1}"
        )
    pairs = []
    lines = iter(rows[1:])
    try:
        for fold in range(folds):
            for _ in range(per_fold):
                name, first, second = next(lines)
                pairs.append(Pair(_image(name, first), _image(name, second), True, fold))
            for _ in range(per_fold):
                name1, first, name2, second = next(lines)
                pairs.append(Pair(_image(name1, first), _image(name2, second), False, fold))
    except ValueError as exc:
        raise ValueError(f"pairs file: malformed pair in fold {fold}: {exc}") from exc
    return pairs


def extract(archive: Path, destination: Path) -> None:
    """Unpack ``archive`` into ``destination``, all or nothing.

    The ``data`` filter refuses absolute paths, ``..`` and links that escape the
    destination; a partial extraction is removed instead of left behind.
    """
    partial = destination.with_name(destination.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    try:
        with tarfile.open(archive) as tar:
            tar.extractall(partial, filter="data")
        partial.replace(destination)
    finally:
        shutil.rmtree(partial, ignore_errors=True)


def prepare_lfw(manifest: DatasetManifest, directory: Path) -> tuple[Path, list[Pair]]:
    """Download (or re-verify) LFW into ``directory``, extract it once, parse the pairs.

    Returns the root that the pairs' image paths are relative to.
    """
    archive = download(manifest.spec("lfw_archive"), directory)
    pairs = download(manifest.spec("lfw_pairs"), directory)
    root = directory / "images"
    if not root.is_dir():
        extract(archive, root)
    return root, parse_pairs(pairs.read_text(encoding="utf-8"))
