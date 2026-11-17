"""Pipelines are built from configuration; calibration must match the technique."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from vaultgate.errors import ConfigError, ModelUnavailableError
from vaultgate.model_store import ModelStore
from vaultgate.pipeline.config import load_pipeline_config
from vaultgate.pipeline.factory import build_frame_source, build_pipeline, check_calibration
from vaultgate.pipeline.thresholds import CalibrationStatus, load_thresholds
from vaultgate.policy.config import Level, load_policy

CONFIG = Path(__file__).resolve().parents[2] / "config"
BLANK = np.full((240, 320, 3), 127, dtype=np.uint8)


def test_classic_pipeline_needs_no_downloaded_models() -> None:
    pipe = build_pipeline(load_pipeline_config(CONFIG / "pipeline.classic.yaml"), models=None)
    assert pipe.detector_id == "haar_frontalface_default"
    assert pipe.model_id == "lbph_r1_n8_g8x8_s96"


def level_points() -> set[str]:
    policy = load_policy(CONFIG / "policy.yaml")
    return {policy.levels.for_level(level).operating_point for level in Level}


def test_classic_pipeline_is_measured_but_serves_no_level() -> None:
    pipe = build_pipeline(load_pipeline_config(CONFIG / "pipeline.classic.yaml"), models=None)
    technique = check_calibration(pipe, load_thresholds(CONFIG / "thresholds.yaml"))
    assert technique.status is CalibrationStatus.CALIBRATED
    assert level_points().isdisjoint(technique.operating_points)


@pytest.mark.models
def test_modern_pipeline_is_measured_for_every_level(model_store: ModelStore) -> None:
    pipe = build_pipeline(load_pipeline_config(CONFIG / "pipeline.yaml"), model_store)
    technique = check_calibration(pipe, load_thresholds(CONFIG / "thresholds.yaml"))
    assert technique.status is CalibrationStatus.CALIBRATED
    assert level_points() <= set(technique.operating_points)
    assert technique.threshold("reference").value == pytest.approx(0.363)


def test_models_are_required_for_cnn_techniques() -> None:
    with pytest.raises(ModelUnavailableError, match="model store"):
        build_pipeline(load_pipeline_config(CONFIG / "pipeline.yaml"), models=None)


def test_missing_eigenfaces_basis_is_unavailable(tmp_path: Path) -> None:
    config_file = tmp_path / "pipeline.yaml"
    config_file.write_text(
        "schema_version: 1\nacquisition: {kind: webcam}\ndetector: {kind: haar}\n"
        f"embedder: {{kind: eigenfaces, basis: '{(tmp_path / 'absent.npz').as_posix()}'}}\n",
        encoding="utf-8",
    )
    with pytest.raises(ModelUnavailableError, match="basis"):
        build_pipeline(load_pipeline_config(config_file), models=None)


def test_calibration_for_another_technique_is_refused(tmp_path: Path) -> None:
    pipe = build_pipeline(load_pipeline_config(CONFIG / "pipeline.classic.yaml"), models=None)
    thresholds_file = tmp_path / "thresholds.yaml"
    thresholds_file.write_text("schema_version: 1\nversion: t\ntechniques: []\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="no calibration"):
        check_calibration(pipe, load_thresholds(thresholds_file))


def test_frame_source_is_built_from_the_acquisition_config(tmp_path: Path) -> None:
    config_file = tmp_path / "pipeline.yaml"
    config_file.write_text(
        "schema_version: 1\n"
        f"acquisition: {{kind: directory, path: '{tmp_path.as_posix()}', loop: true}}\n"
        "detector: {kind: haar}\nembedder: {kind: lbph}\n",
        encoding="utf-8",
    )
    ok, encoded = cv2.imencode(".png", BLANK)
    assert ok
    (tmp_path / "frame.png").write_bytes(encoded.tobytes())
    source = build_frame_source(load_pipeline_config(config_file).acquisition)
    assert source.read().image.shape == BLANK.shape
