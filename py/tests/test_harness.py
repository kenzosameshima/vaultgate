"""The harness, run end to end on a tiny synthetic dataset with a fake detector and embedder."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from policy_fixtures import POLICY
from vaultgate.evaluation.datasets import Pair
from vaultgate.evaluation.harness import evaluate_technique
from vaultgate.evaluation.report import render_markdown, roc_svg, to_json
from vaultgate.evaluation.stress import Condition, blur
from vaultgate.pipeline.classification import Metric
from vaultgate.pipeline.pipeline import FacePipeline
from vaultgate.pipeline.preprocessing import ALIGNMENT_TEMPLATE_112
from vaultgate.pipeline.types import BoundingBox, Detection, Embedding, FaceCrop, Landmarks

# Each identity is a colour; its photos are that colour plus texture.
COLOURS = {
    "ana": (200, 60, 60),
    "bruno": (60, 200, 60),
    "carla": (60, 60, 200),
    "diego": (200, 200, 60),
    "eva": (60, 200, 200),
    "fabio": (200, 60, 200),
}


class CentralFace:
    """Finds one frontal face in the middle of any image that is not black."""

    detector_id = "fake_detector"
    reports_landmarks = True

    def detect(self, image: np.ndarray) -> list[Detection]:
        if image.max() == 0:
            return []
        box = BoundingBox(25, 25, 100, 100)
        scale = box.width / 112
        points = [(box.x + x * scale, box.y + y * scale) for x, y in ALIGNMENT_TEMPLATE_112]
        return [Detection(box, 0.99, Landmarks(*points))]


class MeanColour:
    model_id = "colour_model"
    model_version = "1"
    metric = Metric.COSINE_SIMILARITY

    def embed(self, face: FaceCrop) -> Embedding:
        mean = face.image.reshape(-1, 3).mean(axis=0) - 128
        return np.asarray(mean, dtype=np.float32)


def photo(colour: tuple[int, int, int], seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).integers(-40, 41, (150, 150, 3))
    return np.asarray(np.clip(np.array(colour) + noise, 0, 255), dtype=np.uint8)


@pytest.fixture
def dataset(tmp_path: Path) -> tuple[Path, list[Pair]]:
    for n, (name, colour) in enumerate(COLOURS.items()):
        folder = tmp_path / "lfw" / name
        folder.mkdir(parents=True)
        for k in (1, 2):
            cv2.imencode(".jpg", photo(colour, 10 * n + k))[1].tofile(
                folder / f"{name}_{k:04d}.jpg"
            )
    black = tmp_path / "lfw" / "ana" / "ana_0003.jpg"
    cv2.imencode(".png", np.zeros((150, 150, 3), np.uint8))[1].tofile(black)

    def img(name: str, k: int) -> str:
        return f"lfw/{name}/{name}_{k:04d}.jpg"

    names = list(COLOURS)
    pairs = []
    for fold in (0, 1):
        for name in names:
            pairs.append(Pair(img(name, 1), img(name, 2), True, fold))
        for a, b in zip(names, names[1:] + names[:1], strict=True):
            pairs.append(Pair(img(a, 1), img(b, 2), False, fold))
            pairs.append(Pair(img(a, 2), img(b, 1), False, fold))
    pairs.append(Pair(img("ana", 1), img("ana", 3), True, 1))  # no face in the probe
    return tmp_path, pairs


def run(dataset: tuple[Path, list[Pair]], **kwargs: object):  # type: ignore[no-untyped-def]
    root, pairs = dataset
    pipeline = FacePipeline(detector=CentralFace(), embedder=MeanColour())
    options: dict[str, object] = {
        "far_targets": [0.2],
        "fixed_points": {"reference": 0.9},
        "gate": POLICY.quality,
        "stress": [
            Condition("clean", "none", lambda image: image),
            Condition("blur", "8", blur(8)),
        ],
        "stress_point": "reference",
    }
    options.update(kwargs)
    return evaluate_technique(pipeline, root, pairs, **options)  # type: ignore[arg-type]


def test_separable_identities_score_perfectly(dataset: tuple[Path, list[Pair]]) -> None:
    report = run(dataset)

    assert (report.model_id, report.detector_id) == ("colour_model", "fake_detector")
    assert (report.images, report.images_without_face) == (13, 1)
    assert report.pairs.skipped == 1
    assert len(report.pairs.scores) == 36
    assert report.eer == 0.0
    assert report.accuracy == 1.0
    reference = report.operating_points[0]
    assert reference.name == "reference"
    assert (reference.confusion.far, reference.confusion.frr) == (0.0, 0.0)


def test_operating_points_are_calibrated_for_each_supported_far(
    dataset: tuple[Path, list[Pair]],
) -> None:
    report = run(dataset, far_targets=[0.2, 0.01])

    names = [point.name for point in report.operating_points]
    assert names == ["reference", "far_2e-1"]
    assert report.operating_points[1].confusion.far <= 0.2
    assert len(report.unsupported) == 1
    assert "0.01" in report.unsupported[0]


def test_stress_separates_capture_failures_from_matcher_errors(
    dataset: tuple[Path, list[Pair]],
) -> None:
    report = run(dataset)

    clean, blurred = report.stress
    assert (clean.kind, blurred.kind) == ("clean", "blur")
    assert (clean.genuine, clean.impostor) == (6, 12)  # fold 0 only
    assert clean.gate_rejected == 0
    assert clean.door.frr == 0.0
    # Heavy blur keeps the colour (the matcher still accepts) but fails the sharpness gate.
    assert blurred.matcher.frr == 0.0
    assert blurred.gate_rejected == 18
    assert blurred.door.frr == 1.0
    assert blurred.door.far == 0.0


def test_reports_render(dataset: tuple[Path, list[Pair]]) -> None:
    report = run(dataset)

    assert "colour_model" in render_markdown([report], {"dataset": "synthetic"})
    svg = roc_svg([report])
    assert svg.startswith("<svg")
    assert "colour_model" in svg
    assert to_json([report])[0]["eer"] == 0.0
