"""Phase 2: photometric steps behave as named; alignment maps landmarks onto the template."""

import math

import cv2
import numpy as np
import pytest

from vaultgate.pipeline.preprocessing import (
    ALIGNMENT_TEMPLATE_112,
    Clahe,
    Denoise,
    FaceAligner,
    GammaCorrection,
    PreprocessingChain,
)
from vaultgate.pipeline.types import BoundingBox, Detection, Landmarks


def flat(value: int, shape: tuple[int, ...] = (64, 64)) -> np.ndarray:
    return np.full(shape, value, dtype=np.uint8)


def test_gamma_above_one_brightens_and_below_one_darkens() -> None:
    dark = flat(40)
    assert GammaCorrection(2.0).apply(dark).mean() > dark.mean()
    assert GammaCorrection(0.5).apply(dark).mean() < dark.mean()
    assert np.array_equal(GammaCorrection(1.0).apply(dark), dark)


def test_gamma_keeps_shape_and_dtype() -> None:
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    out = GammaCorrection(1.8).apply(image)
    assert out.shape == image.shape
    assert out.dtype == np.uint8


def test_clahe_increases_local_contrast_of_a_washed_out_image() -> None:
    gradient = np.tile(np.linspace(100, 140, 128, dtype=np.uint8), (128, 1))
    assert Clahe(clip_limit=4.0, tile_grid=8).apply(gradient).std() > gradient.std()


def test_clahe_on_a_colour_image_keeps_three_channels() -> None:
    image = np.random.default_rng(0).integers(90, 150, size=(64, 64, 3), dtype=np.uint8)
    assert Clahe().apply(image).shape == (64, 64, 3)


@pytest.mark.parametrize("method", ["bilateral", "nl_means"])
def test_denoise_reduces_noise_on_a_flat_image(method: str) -> None:
    rng = np.random.default_rng(1)
    noisy = np.clip(128 + rng.normal(0, 20, size=(64, 64, 3)), 0, 255).astype(np.uint8)
    assert Denoise(method, strength=10).apply(noisy).std() < noisy.std()


def test_chain_applies_steps_in_order_and_empty_chain_is_identity() -> None:
    image = flat(90)
    chained = PreprocessingChain([GammaCorrection(2.0), GammaCorrection(0.5)]).apply(image)
    assert np.allclose(chained.astype(int), image.astype(int), atol=2)
    assert PreprocessingChain([]).apply(image) is image


# --- geometric normalization ------------------------------------------------------


def _similarity(angle_deg: float, scale: float, tx: float, ty: float) -> np.ndarray:
    a = math.radians(angle_deg)
    return np.array(
        [
            [scale * math.cos(a), -scale * math.sin(a), tx],
            [scale * math.sin(a), scale * math.cos(a), ty],
        ]
    )


def _scene_with_landmark_dots(transform: np.ndarray) -> tuple[np.ndarray, Landmarks]:
    """Draw five dots where a transformed face template would put its landmarks."""
    points = ALIGNMENT_TEMPLATE_112 @ transform[:, :2].T + transform[:, 2]
    image = np.zeros((400, 400, 3), dtype=np.uint8)
    for x, y in points:
        cv2.circle(image, (round(x), round(y)), 3, (255, 255, 255), -1)
    p = [(float(x), float(y)) for x, y in points]
    return image, Landmarks(p[0], p[1], p[2], p[3], p[4])


def test_alignment_maps_landmarks_onto_the_template() -> None:
    image, landmarks = _scene_with_landmark_dots(_similarity(20, 1.6, 120, 90))
    detection = Detection(BoundingBox(100, 80, 200, 220), 0.99, landmarks)
    crop = FaceAligner(output_size=112).align(image, detection)
    assert crop.aligned
    assert crop.image.shape == (112, 112, 3)
    for x, y in ALIGNMENT_TEMPLATE_112:
        patch = crop.image[int(y) - 2 : int(y) + 3, int(x) - 2 : int(x) + 3]
        assert patch.max() > 200, f"no landmark dot near template point ({x:.0f}, {y:.0f})"


def test_alignment_template_scales_with_the_output_size() -> None:
    image, landmarks = _scene_with_landmark_dots(_similarity(0, 1.0, 100, 100))
    crop = FaceAligner(output_size=224).align(
        image, Detection(BoundingBox(0, 0, 1, 1), 1, landmarks)
    )
    assert crop.image.shape == (224, 224, 3)
    x, y = ALIGNMENT_TEMPLATE_112[2] * 2
    assert crop.image[int(y) - 3 : int(y) + 4, int(x) - 3 : int(x) + 4].max() > 200


def test_without_landmarks_the_box_is_cropped_with_margin_and_resized() -> None:
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    image[50:150, 100:200] = 255
    crop = FaceAligner(output_size=64, margin=0.0).align(
        image, Detection(BoundingBox(100, 50, 100, 100), 1.0)
    )
    assert not crop.aligned
    assert crop.image.shape == (64, 64, 3)
    assert crop.image.mean() > 250


def test_box_at_the_image_border_is_clipped_not_an_error() -> None:
    image = np.full((100, 100, 3), 7, dtype=np.uint8)
    crop = FaceAligner(output_size=32).align(image, Detection(BoundingBox(80, 80, 60, 60), 1.0))
    assert crop.image.shape == (32, 32, 3)


def test_degenerate_landmarks_fall_back_to_cropping() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    same = (50.0, 50.0)
    detection = Detection(BoundingBox(20, 20, 60, 60), 1.0, Landmarks(same, same, same, same, same))
    crop = FaceAligner(output_size=48).align(image, detection)
    assert not crop.aligned
    assert crop.image.shape == (48, 48, 3)
