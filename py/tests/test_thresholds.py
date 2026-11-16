"""Per-technique calibration: declared directions, metric ranges, named operating points."""

from pathlib import Path

import pytest

from vaultgate.errors import ConfigError
from vaultgate.pipeline.classification import Metric, Score
from vaultgate.pipeline.thresholds import CalibrationStatus, load_thresholds

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"

VALID = """
schema_version: 1
version: "test.1"
techniques:
  - model_id: sface_2021dec
    detector_id: yunet_2023mar
    metric: cosine_similarity
    direction: higher_is_more_similar
    status: calibrated
    source: unit test
    operating_points:
      far_1e-3: {threshold: 0.45, far: 0.0009, impostor_pairs: 10000}
  - model_id: lbph
    detector_id: haar
    metric: chi_square_distance
    direction: lower_is_more_similar
    status: uncalibrated
    source: unit test
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "thresholds.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_file_resolves_a_threshold_in_the_technique_metric(tmp_path: Path) -> None:
    config = load_thresholds(write(tmp_path, VALID))
    technique = config.technique("sface_2021dec", "yunet_2023mar")
    threshold = technique.threshold("far_1e-3")
    assert threshold.metric is Metric.COSINE_SIMILARITY
    assert threshold.accepts(Score(0.5, Metric.COSINE_SIMILARITY))
    assert not threshold.accepts(Score(0.4, Metric.COSINE_SIMILARITY))


def test_direction_must_agree_with_the_metric(tmp_path: Path) -> None:
    text = VALID.replace("direction: higher_is_more_similar", "direction: lower_is_more_similar")
    with pytest.raises(ConfigError, match="direction"):
        load_thresholds(write(tmp_path, text))


def test_threshold_must_lie_in_the_metric_range(tmp_path: Path) -> None:
    text = VALID.replace("threshold: 0.45", "threshold: 1.5")
    with pytest.raises(ConfigError, match="range"):
        load_thresholds(write(tmp_path, text))


def test_calibrated_points_must_report_measured_far(tmp_path: Path) -> None:
    text = VALID.replace(", far: 0.0009, impostor_pairs: 10000", "")
    with pytest.raises(ConfigError, match="measured"):
        load_thresholds(write(tmp_path, text))


def test_uncalibrated_techniques_cannot_declare_operating_points(tmp_path: Path) -> None:
    text = VALID + "    operating_points:\n      x: {threshold: 0.1}\n"
    with pytest.raises(ConfigError, match="uncalibrated"):
        load_thresholds(write(tmp_path, text))


def test_uncalibrated_technique_yields_no_threshold(tmp_path: Path) -> None:
    technique = load_thresholds(write(tmp_path, VALID)).technique("lbph", "haar")
    assert technique.status is CalibrationStatus.UNCALIBRATED
    with pytest.raises(ConfigError, match="not calibrated"):
        technique.threshold("far_1e-3")


def test_unknown_operating_point_is_a_config_error(tmp_path: Path) -> None:
    technique = load_thresholds(write(tmp_path, VALID)).technique("sface_2021dec", "yunet_2023mar")
    with pytest.raises(ConfigError, match="far_1e-9"):
        technique.threshold("far_1e-9")


def test_unknown_technique_is_a_config_error(tmp_path: Path) -> None:
    config = load_thresholds(write(tmp_path, VALID))
    with pytest.raises(ConfigError, match="no calibration"):
        config.technique("sface_2021dec", "haar")


def test_duplicate_techniques_are_rejected(tmp_path: Path) -> None:
    duplicated = VALID + VALID.split("techniques:\n", 1)[1]
    with pytest.raises(ConfigError, match="duplicate"):
        load_thresholds(write(tmp_path, duplicated))


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"sauce: unknown key"):
        load_thresholds(write(tmp_path, VALID.replace("source: unit test", "sauce: x", 1)))


def test_require_metric_refuses_an_embedder_of_another_metric(tmp_path: Path) -> None:
    technique = load_thresholds(write(tmp_path, VALID)).technique("sface_2021dec", "yunet_2023mar")
    technique.require_metric(Metric.COSINE_SIMILARITY)
    with pytest.raises(ConfigError, match="euclidean_distance"):
        technique.require_metric(Metric.EUCLIDEAN_DISTANCE)


def test_committed_thresholds_file_is_valid() -> None:
    config = load_thresholds(REPO_CONFIG / "thresholds.yaml")
    assert config.techniques
