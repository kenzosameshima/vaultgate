"""pipeline.yaml is validated strictly: unknown keys and out-of-range values are errors."""

from pathlib import Path

import pytest

from vaultgate.errors import ConfigError
from vaultgate.pipeline.config import (
    HaarConfig,
    LbphConfig,
    SFaceConfig,
    WebcamConfig,
    YuNetConfig,
    load_pipeline_config,
)

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"

MINIMAL = """
schema_version: 1
acquisition: {kind: webcam}
detector: {kind: yunet}
embedder: {kind: sface}
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "pipeline.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_minimal_config_uses_documented_defaults(tmp_path: Path) -> None:
    config = load_pipeline_config(write(tmp_path, MINIMAL))
    assert isinstance(config.acquisition, WebcamConfig)
    assert config.acquisition.index == 0
    assert isinstance(config.detector, YuNetConfig)
    assert config.detector.model == "yunet_2023mar"
    assert isinstance(config.embedder, SFaceConfig)
    assert config.alignment.output_size == 112
    assert config.preprocessing.frame == []
    assert config.preprocessing.face == []


def test_classic_techniques_are_selected_by_kind(tmp_path: Path) -> None:
    text = MINIMAL.replace("{kind: yunet}", "{kind: haar, min_neighbors: 4}").replace(
        "{kind: sface}", "{kind: lbph, grid: 6}"
    )
    config = load_pipeline_config(write(tmp_path, text))
    assert isinstance(config.detector, HaarConfig)
    assert config.detector.min_neighbors == 4
    assert isinstance(config.embedder, LbphConfig)
    assert config.embedder.grid == 6


def test_preprocessing_steps_are_parsed_in_order(tmp_path: Path) -> None:
    text = MINIMAL + (
        "preprocessing:\n"
        "  frame: [{kind: gamma, gamma: 1.5}, {kind: denoise, method: nl_means}]\n"
        "  face: [{kind: clahe, clip_limit: 3.0}]\n"
    )
    config = load_pipeline_config(write(tmp_path, text))
    assert [step.kind for step in config.preprocessing.frame] == ["gamma", "denoise"]
    assert [step.kind for step in config.preprocessing.face] == ["clahe"]


@pytest.mark.parametrize(
    ("original", "replacement", "field"),
    [
        ("{kind: webcam}", "{kind: webcam, index: -1}", "index"),
        ("{kind: yunet}", "{kind: yunet, score_threshold: 1.5}", "score_threshold"),
        ("{kind: yunet}", "{kind: haar, scale_factor: 1.0}", "scale_factor"),
        ("{kind: yunet}", "{kind: mtcnn}", "detector"),
        ("{kind: sface}", "{kind: lbph, grid: 0}", "grid"),
    ],
)
def test_invalid_values_name_the_offending_field(
    tmp_path: Path, original: str, replacement: str, field: str
) -> None:
    with pytest.raises(ConfigError, match=field):
        load_pipeline_config(write(tmp_path, MINIMAL.replace(original, replacement)))


def test_invalid_preprocessing_step_is_rejected(tmp_path: Path) -> None:
    text = MINIMAL + "preprocessing:\n  frame: [{kind: gamma, gamma: 0}]\n"
    with pytest.raises(ConfigError, match="gamma"):
        load_pipeline_config(write(tmp_path, text))


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"detecter: unknown key"):
        load_pipeline_config(write(tmp_path, MINIMAL + "detecter: {kind: haar}\n"))


def test_sface_requires_112_pixel_aligned_faces(tmp_path: Path) -> None:
    text = MINIMAL + "alignment: {output_size: 96}\n"
    with pytest.raises(ConfigError, match="112"):
        load_pipeline_config(write(tmp_path, text))


def test_unsupported_schema_version_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="schema_version"):
        load_pipeline_config(
            write(tmp_path, MINIMAL.replace("schema_version: 1", "schema_version: 2"))
        )


@pytest.mark.parametrize("text", ["- just\n- a list\n", "acquisition: [unclosed\n", ""])
def test_malformed_yaml_is_a_config_error(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError):
        load_pipeline_config(write(tmp_path, text))


def test_missing_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_pipeline_config(tmp_path / "absent.yaml")


@pytest.mark.parametrize("name", ["pipeline.yaml", "pipeline.classic.yaml"])
def test_committed_pipeline_files_are_valid(name: str) -> None:
    load_pipeline_config(REPO_CONFIG / name)
