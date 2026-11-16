"""Phase 4: embeddings with known properties (worked LBP example, PCA round trip, SFace)."""

from pathlib import Path

import numpy as np
import pytest

from vaultgate.errors import ModelUnavailableError
from vaultgate.model_store import ModelStore
from vaultgate.pipeline.classification import Metric
from vaultgate.pipeline.features import (
    EigenBasis,
    EigenfacesEmbedder,
    LbphEmbedder,
    SFaceEmbedder,
    fit_eigenbasis,
    lbp_codes,
)
from vaultgate.pipeline.types import FaceCrop


def crop(image: np.ndarray) -> FaceCrop:
    return FaceCrop(image, aligned=True)


def random_face(seed: int, size: int = 112) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(size, size, 3), dtype=np.uint8)


# --- LBPH -------------------------------------------------------------------


def test_lbp_code_worked_example() -> None:
    # Neighbours read clockwise from the top-left, most significant bit first;
    # a bit is 1 when the neighbour is >= the centre (50):
    # 10:0 20:0 30:0 60:1 90:1 80:1 70:1 40:0 -> 0b00011110 = 30
    patch = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], dtype=np.uint8)
    assert lbp_codes(patch).tolist() == [[30]]


def test_flat_region_has_every_neighbour_set() -> None:
    assert np.all(lbp_codes(np.full((5, 5), 77, dtype=np.uint8)) == 255)


def test_lbph_embedding_is_one_normalized_histogram_per_cell() -> None:
    embedder = LbphEmbedder(grid=4, input_size=64)
    embedding = embedder.embed(crop(random_face(0)))
    assert embedding.dtype == np.float32
    assert embedding.shape == (4 * 4 * 256,)
    assert np.allclose(embedding.reshape(16, 256).sum(axis=1), 1.0)
    assert embedder.metric is Metric.CHI_SQUARE_DISTANCE
    assert embedder.model_id == "lbph_r1_n8_g4x4_s64"


def test_lbph_ignores_a_uniform_brightness_shift() -> None:
    base = np.random.default_rng(3).integers(20, 200, size=(64, 64), dtype=np.uint8)
    embedder = LbphEmbedder(grid=4, input_size=64)
    shifted = (base + 30).astype(np.uint8)
    assert np.array_equal(embedder.embed(crop(base)), embedder.embed(crop(shifted)))


# --- Eigenfaces ---------------------------------------------------------------


def training_faces(count: int = 30) -> list[np.ndarray]:
    return [random_face(seed, size=32) for seed in range(count)]


def test_eigenbasis_projects_to_the_requested_dimension() -> None:
    basis = fit_eigenbasis(training_faces(), n_components=10, input_size=32)
    embedder = EigenfacesEmbedder(basis)
    embedding = embedder.embed(crop(random_face(99, size=32)))
    assert embedding.shape == (10,)
    assert embedding.dtype == np.float32
    assert embedder.metric is Metric.EUCLIDEAN_DISTANCE
    assert embedder.model_id == "eigenfaces_k10_s32"


def test_eigenbasis_components_are_orthonormal() -> None:
    basis = fit_eigenbasis(training_faces(), n_components=8, input_size=32)
    gram = basis.components @ basis.components.T
    assert np.allclose(gram, np.eye(8), atol=1e-4)


def test_eigenbasis_round_trips_through_a_file(tmp_path: Path) -> None:
    basis = fit_eigenbasis(training_faces(), n_components=6, input_size=32)
    basis.save(tmp_path / "basis.npz")
    loaded = EigenBasis.load(tmp_path / "basis.npz")
    face = crop(random_face(7, size=32))
    assert np.array_equal(
        EigenfacesEmbedder(basis).embed(face), EigenfacesEmbedder(loaded).embed(face)
    )
    assert loaded.version == basis.version


def test_more_components_than_samples_is_rejected() -> None:
    with pytest.raises(ValueError, match="components"):
        fit_eigenbasis(training_faces(5), n_components=10, input_size=32)


def test_unreadable_basis_is_unavailable(tmp_path: Path) -> None:
    path = tmp_path / "basis.npz"
    path.write_bytes(b"garbage")
    with pytest.raises(ModelUnavailableError, match="basis"):
        EigenBasis.load(path)


# --- SFace -------------------------------------------------------------------


@pytest.mark.models
def test_sface_produces_a_deterministic_128_dimensional_embedding(model_store: ModelStore) -> None:
    embedder = SFaceEmbedder(model_store.path("sface_2021dec"), "sface_2021dec", "test")
    face = crop(random_face(5))
    first, second = embedder.embed(face), embedder.embed(face)
    assert first.shape == (128,)
    assert first.dtype == np.float32
    assert np.all(np.isfinite(first))
    assert np.array_equal(first, second)
    assert embedder.metric is Metric.COSINE_SIMILARITY
