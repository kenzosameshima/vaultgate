"""Stress conditions degrade a probe in a controlled, measurable way."""

import cv2
import numpy as np

from vaultgate.evaluation.stress import STRESS_SET, blur, low_light, occlusion, rotation


def textured() -> np.ndarray:
    return np.random.default_rng(1).integers(40, 216, (200, 160, 3), dtype=np.uint8)


def sharpness(image: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def test_blur_lowers_sharpness() -> None:
    image = textured()
    blurred = blur(3)(image)
    assert blurred.shape == image.shape
    assert blurred.dtype == np.uint8
    assert sharpness(blurred) < sharpness(image) / 10


def test_low_light_scales_the_intensity() -> None:
    image = np.full((10, 10, 3), 200, dtype=np.uint8)
    assert int(low_light(0.25)(image).mean()) == 50


def test_occlusion_covers_a_band_across_the_lower_face() -> None:
    image = np.full((200, 160, 3), 255, dtype=np.uint8)
    covered = occlusion(0.2)(image)
    assert np.all(covered[110:150, 40:120] == 0)
    assert np.all(covered[:110] == 255)
    assert np.all(covered[150:] == 255)
    assert np.all(covered[:, :40] == 255)


def test_rotation_turns_the_image_counter_clockwise() -> None:
    image = np.zeros((101, 101, 3), dtype=np.uint8)
    image[50, 90] = 255  # right of the centre
    turned = rotation(90)(image)
    y, x = np.unravel_index(np.argmax(turned[:, :, 0]), turned.shape[:2])
    assert abs(x - 50) <= 1
    assert abs(y - 10) <= 1  # now above the centre


def test_the_stress_set_has_a_baseline_and_three_levels_per_kind() -> None:
    kinds = [condition.kind for condition in STRESS_SET]
    assert kinds[0] == "clean"
    for kind in ("blur", "low_light", "occlusion", "rotation"):
        assert kinds.count(kind) == 3
