"""Differential test: the Python CLI and the Rust `vaultgate-core` binary, side by side.

Both start from copies of the same enrolled database and run the same scenario
against the same vision service. They must print the same lines with the same
exit status, write equivalent audit records, and verify each other's chain.

The binary comes from ``VAULTGATE_CORE_BIN`` or ``core/target/debug``. Without
it the test is skipped, unless ``VAULTGATE_REQUIRE_CORE=1`` (set by
``uv run tasks.py test --only rust``), which turns a missing binary into a failure.
"""

import json
import math
import os
import shutil
import sqlite3
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from test_cli import ANA, REPO, STRANGER, FaceAtTheDoor, fake_pipeline
from vaultgate import cli
from vaultgate.vision_service import RunningServer, serve

UNREACHABLE = "127.0.0.1:9"
# Fields that differ by construction: identifiers, clocks, the per-implementation
# configuration digest and free text.
VOLATILE = {"request_id", "decided_at", "config_digest", "detail"}


def core_binary() -> Path:
    name = "vaultgate-core.exe" if os.name == "nt" else "vaultgate-core"
    path = Path(os.environ.get("VAULTGATE_CORE_BIN", REPO / "core" / "target" / "debug" / name))
    if not path.is_file():
        message = f"no vaultgate-core binary at {path}; build it with `cargo build`"
        if os.environ.get("VAULTGATE_REQUIRE_CORE") == "1":
            pytest.fail(message)
        pytest.skip(message)
    return path


@pytest.fixture
def doors() -> Iterator[dict[str, str]]:
    servers: list[RunningServer] = [
        serve(FaceAtTheDoor(ANA), host="127.0.0.1", port=0),
        serve(FaceAtTheDoor(STRANGER), host="127.0.0.1", port=0),
    ]
    yield {"ana": servers[0].address, "stranger": servers[1].address, "none": UNREACHABLE}
    for server in servers:
        server.stop(grace=0)


# (level, claim, face at the door)
SCENARIO = [
    ("general", None, "ana"),
    ("general", None, "stranger"),
    ("director", None, "ana"),
    ("minister", None, "ana"),
    ("minister", "ana", "ana"),
    ("general", "ana", "stranger"),
    ("general", "ana", "stranger"),
    ("general", "ana", "ana"),
    ("general", None, "none"),
]


@pytest.fixture
def images(tmp_path: Path) -> Path:
    """Textured stand-ins for photos; the fake pipeline finds one face in each."""
    folder = tmp_path / "ana"
    folder.mkdir()
    rng = np.random.default_rng(3)
    for n in range(2):
        image = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        cv2.imencode(".png", image)[1].tofile(folder / f"{n}.png")
    return folder


def options(home: Path) -> list[str]:
    return [
        "--db", str(home / "vaultgate.db"),
        "--key", str(home / "templates.key"),
        "--policy", str(REPO / "config" / "policy.yaml"),
        "--thresholds", str(REPO / "config" / "thresholds.yaml"),
    ]  # fmt: skip


def attempt_args(level: str, claim: str | None, vision: str, timeout: int = 1) -> list[str]:
    args = ["authenticate", "--station", "door-1", "--level", level, "--vision", vision]
    args += ["--timeout", str(timeout)]
    return args + (["--claim", claim] if claim else [])


def events(home: Path) -> list[dict[str, Any]]:
    db = sqlite3.connect(home / "vaultgate.db")
    try:
        rows = db.execute("SELECT record FROM audit ORDER BY seq").fetchall()
    finally:
        db.close()
    return [json.loads(text)["event"] for (text,) in rows]


def same_event(python: dict[str, Any], rust: dict[str, Any]) -> bool:
    keys = (python.keys() | rust.keys()) - VOLATILE - {"score"}
    if any(python.get(k) != rust.get(k) for k in keys):
        return False
    a, b = python.get("score"), rust.get("score")
    return a == b or (a is not None and b is not None and math.isclose(a, b, abs_tol=1e-6))


def test_python_and_rust_decide_and_audit_alike(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    images: Path,
    doors: dict[str, str],
) -> None:
    binary = core_binary()
    base = tmp_path / "base"
    fake_pipeline(monkeypatch)
    assert cli.main([*options(base), "init"]) == 0
    enrol = ["enrol", "ana", "--clearance", "general", "--images", str(images), "--samples", "2"]
    assert cli.main([*options(base), *enrol]) == 0
    capsys.readouterr()
    python_home, rust_home = tmp_path / "python", tmp_path / "rust"
    shutil.copytree(base, python_home)
    shutil.copytree(base, rust_home)

    for level, claim, face in SCENARIO:
        args = attempt_args(level, claim, doors[face])
        python_code = cli.main([*options(python_home), *args])
        python_out = capsys.readouterr().out
        rust = subprocess.run(
            [binary, *options(rust_home), *args], capture_output=True, text=True, check=False
        )
        assert (rust.returncode, rust.stdout) == (python_code, python_out), (args, rust.stderr)

    python_events, rust_events = events(python_home), events(rust_home)
    assert len(python_events) == len(rust_events) == 1 + len(SCENARIO)  # one enrolment
    for p, r in zip(python_events, rust_events, strict=True):
        assert same_event(p, r), (p, r)

    # Each implementation verifies the chain the other wrote.
    assert cli.main([*options(rust_home), "audit", "verify"]) == 0
    python_verdict = capsys.readouterr().out
    verified = subprocess.run(
        [binary, *options(python_home), "audit", "verify"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (verified.returncode, verified.stdout) == (0, python_verdict)


def test_rust_refuses_usage_and_configuration_errors(tmp_path: Path) -> None:
    binary = core_binary()
    cases = [
        ["authenticate", "--station", "door 1", "--level", "general"],
        ["authenticate", "--station", "door-1", "--level", "general", "--claim", "Ana"],
        ["authenticate", "--station", "door-1", "--level", "general"],  # no database
        ["audit", "verify"],
    ]
    for args in cases:
        result = subprocess.run(
            [binary, *options(tmp_path), *args], capture_output=True, text=True, check=False
        )
        assert result.returncode == 2, (args, result.stdout, result.stderr)
