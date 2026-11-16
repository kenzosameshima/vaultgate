"""Loading and validating YAML configuration files.

Every configuration file is parsed with ``yaml.safe_load`` and validated by a
strict Pydantic model: unknown keys, wrong types and out-of-range values are
errors, reported with the path of the offending field.
"""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from vaultgate.errors import ConfigError


class StrictModel(BaseModel):
    """Base for configuration models: immutable, and no unknown keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def _describe(exc: ValidationError) -> str:
    problems = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        message = "unknown key" if error["type"] == "extra_forbidden" else error["msg"]
        problems.append(f"{location}: {message}")
    return "; ".join(problems)


def load_model[M: BaseModel](path: Path, model: type[M]) -> M:
    """Read ``path`` as YAML and validate it as ``model``; raise ``ConfigError`` otherwise."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"{path}: {_describe(exc)}") from exc
