"""Phase 4 (feature extraction): turn a face crop into an embedding.

Each embedder declares the metric its embeddings are compared with, so phase 5
never has to guess whether a score is a similarity or a distance:

- LBPH: local binary pattern histograms (texture), chi-square distance.
- Eigenfaces: projection on a PCA basis fitted to training faces, Euclidean distance.
- SFace: CNN embedding from OpenCV Zoo, cosine similarity.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self

import cv2
import numpy as np
import numpy.typing as npt

from vaultgate.errors import ModelUnavailableError
from vaultgate.pipeline.classification import Metric
from vaultgate.pipeline.imaging import to_bgr, to_gray
from vaultgate.pipeline.types import Embedding, FaceCrop, Image

LBP_BINS = 256
SFACE_INPUT = 112


class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def model_version(self) -> str: ...

    @property
    def metric(self) -> Metric: ...

    def embed(self, face: FaceCrop) -> Embedding: ...


def _square_gray(image: Image, size: int) -> Image:
    gray = to_gray(image)
    if gray.shape != (size, size):
        gray = np.asarray(cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA), np.uint8)
    return gray


# --- LBPH -------------------------------------------------------------------

# Neighbour offsets (dy, dx) clockwise from the top-left; the first one is the
# most significant bit of the code.
_LBP_NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))


def lbp_codes(gray: Image) -> npt.NDArray[np.uint8]:
    """8-neighbour, radius-1 local binary pattern of every interior pixel.

    A bit is set when the neighbour is greater than or equal to the centre.
    """
    g = gray.astype(np.int16)
    height, width = g.shape
    centre = g[1 : height - 1, 1 : width - 1]
    codes = np.zeros(centre.shape, dtype=np.uint8)
    for bit, (dy, dx) in zip(range(7, -1, -1), _LBP_NEIGHBOURS, strict=True):
        neighbour = g[1 + dy : height - 1 + dy, 1 + dx : width - 1 + dx]
        codes |= (neighbour >= centre).astype(np.uint8) << np.uint8(bit)
    return codes


class LbphEmbedder:
    """Concatenated, per-cell normalized LBP histograms over a ``grid x grid`` layout."""

    metric = Metric.CHI_SQUARE_DISTANCE
    model_version = "1"

    def __init__(self, grid: int = 8, input_size: int = 96) -> None:
        self._grid = grid
        self._size = input_size
        self.model_id = f"lbph_r1_n8_g{grid}x{grid}_s{input_size}"

    def embed(self, face: FaceCrop) -> Embedding:
        codes = lbp_codes(_square_gray(face.image, self._size))
        histograms = []
        for band in np.array_split(codes, self._grid, axis=0):
            for cell in np.array_split(band, self._grid, axis=1):
                counts = np.bincount(cell.ravel(), minlength=LBP_BINS)
                histograms.append(counts / max(cell.size, 1))
        return np.concatenate(histograms).astype(np.float32)


# --- Eigenfaces ---------------------------------------------------------------


@dataclass(frozen=True)
class EigenBasis:
    """Mean face and principal components of a training set (row-major vectors)."""

    mean: npt.NDArray[np.float32]
    components: npt.NDArray[np.float32]
    input_size: int

    @property
    def version(self) -> str:
        digest = hashlib.sha256(self.mean.tobytes() + self.components.tobytes())
        return digest.hexdigest()[:12]

    def save(self, path: Path) -> None:
        with path.open("wb") as stream:
            np.savez(
                stream,
                mean=self.mean,
                components=self.components,
                input_size=np.array(self.input_size),
            )

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            with np.load(path, allow_pickle=False) as data:
                return cls(
                    mean=np.asarray(data["mean"], dtype=np.float32),
                    components=np.asarray(data["components"], dtype=np.float32),
                    input_size=int(data["input_size"]),
                )
        except (OSError, KeyError, ValueError) as exc:
            raise ModelUnavailableError(f"cannot load the Eigenfaces basis {path}: {exc}") from exc


def _face_vector(image: Image, size: int) -> npt.NDArray[np.float64]:
    return _square_gray(image, size).astype(np.float64).ravel() / 255.0


def fit_eigenbasis(faces: Sequence[Image], *, n_components: int, input_size: int) -> EigenBasis:
    """Fit a PCA basis with an SVD of the mean-centred training faces."""
    samples = np.stack([_face_vector(face, input_size) for face in faces])
    if not 0 < n_components <= min(samples.shape):
        raise ValueError(
            f"cannot keep {n_components} components from {samples.shape[0]} samples "
            f"of dimension {samples.shape[1]}"
        )
    mean = samples.mean(axis=0)
    _, _, vt = np.linalg.svd(samples - mean, full_matrices=False)
    return EigenBasis(
        mean=mean.astype(np.float32),
        components=vt[:n_components].astype(np.float32),
        input_size=input_size,
    )


class EigenfacesEmbedder:
    """Coordinates of the face in the Eigenfaces basis."""

    metric = Metric.EUCLIDEAN_DISTANCE

    def __init__(self, basis: EigenBasis) -> None:
        self._basis = basis
        self.model_id = f"eigenfaces_k{basis.components.shape[0]}_s{basis.input_size}"
        self.model_version = basis.version

    def embed(self, face: FaceCrop) -> Embedding:
        vector = _face_vector(face.image, self._basis.input_size) - self._basis.mean
        return (self._basis.components @ vector).astype(np.float32)


# --- SFace -------------------------------------------------------------------


class SFaceEmbedder:
    """SFace (OpenCV Zoo) on a 112x112 aligned BGR face."""

    metric = Metric.COSINE_SIMILARITY

    def __init__(self, model_path: Path, model_id: str, model_version: str) -> None:
        self.model_id = model_id
        self.model_version = model_version
        try:
            self._net = cv2.FaceRecognizerSF.create(str(model_path), "")
        except cv2.error as exc:
            raise ModelUnavailableError(f"cannot load SFace from {model_path}: {exc}") from exc

    def embed(self, face: FaceCrop) -> Embedding:
        image = to_bgr(face.image)
        if image.shape[:2] != (SFACE_INPUT, SFACE_INPUT):
            image = np.asarray(cv2.resize(image, (SFACE_INPUT, SFACE_INPUT)), dtype=np.uint8)
        return np.asarray(self._net.feature(image), dtype=np.float32).ravel()
