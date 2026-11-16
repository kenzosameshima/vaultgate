"""Shared fixtures.

Tests marked ``models`` need the pinned model weights in ``data/models``
(``uv run tasks.py fetch-models``). Without them they are skipped, unless
``VAULTGATE_REQUIRE_MODELS=1`` (set in CI), which turns a missing model into a
failure so the tests cannot be skipped silently.
"""

import os
from pathlib import Path

import pytest
from hypothesis import settings

from vaultgate.errors import ModelUnavailableError
from vaultgate.model_store import ModelStore, load_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_MODELS = ("yunet_2023mar", "sface_2021dec")

# Property tests: no per-example deadline (CI machines vary); in CI, more
# examples and a fixed seed so a failure reproduces exactly.
settings.register_profile("local", deadline=None, max_examples=200)
settings.register_profile("ci", deadline=None, max_examples=500, derandomize=True)
settings.load_profile("ci" if os.environ.get("CI") else "local")


@pytest.fixture(scope="session")
def model_store() -> ModelStore:
    store = ModelStore(
        load_manifest(REPO_ROOT / "config" / "models.yaml"), REPO_ROOT / "data" / "models"
    )
    for model_id in PIPELINE_MODELS:
        try:
            store.path(model_id)
        except ModelUnavailableError as exc:
            if os.environ.get("VAULTGATE_REQUIRE_MODELS") == "1":
                pytest.fail(str(exc))
            pytest.skip(f"{exc} (set VAULTGATE_REQUIRE_MODELS=1 to fail instead)")
    return store
