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
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from test_cli import ANA, REPO, STRANGER, FaceAtTheDoor, fake_pipeline
from vaultgate import cli
from vaultgate.errors import CaptureStoppedError
from vaultgate.issuing import Language, prompt
from vaultgate.pipeline.challenge import Stopped
from vaultgate.v1 import evidence_pb2
from vaultgate.vision_service import RunningServer, serve

UNREACHABLE = "127.0.0.1:9"
POLICY = REPO / "config" / "policy.yaml"
# Fields that differ by construction: identifiers, clocks, the per-implementation
# configuration digest and free text.
VOLATILE = {"request_id", "decided_at", "config_digest", "detail"}
# Each core draws its own turns, at its own time.
DRAWN = {"turns", "issued_at"}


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


# An unknown claim is asked like any other. Not reaching the service does not count;
# three failures to answer lock.
ASKED_FACES = ["none", "ana", "ana", "ana", "ana"]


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


def policy_that_asks(folder: Path, **liveness: object) -> Path:
    """The shipped policy, made to ask for the challenge at level 1. Test-only: calibrated."""
    policy = yaml.safe_load(POLICY.read_text(encoding="utf-8"))
    policy["liveness"].update(status="calibrated", **liveness)
    policy["levels"]["general"]["liveness"] = "required"
    path = folder / "policy-that-asks.yaml"
    path.write_text(yaml.safe_dump(policy), encoding="utf-8")
    return path


def options(home: Path, policy: Path = POLICY) -> list[str]:
    return [
        "--db", str(home / "vaultgate.db"),
        "--key", str(home / "templates.key"),
        "--policy", str(policy),
        "--thresholds", str(REPO / "config" / "thresholds.yaml"),
    ]  # fmt: skip


def attempt_args(
    level: str, claim: str | None, vision: str, timeout: int = 1, language: str | None = None
) -> list[str]:
    spoken = ["--language", language] if language else []
    args = ["authenticate", "--station", "door-1", "--level", level, "--vision", vision]
    args += ["--timeout", str(timeout), *spoken]
    return args + (["--claim", claim] if claim else [])


def events(home: Path) -> list[dict[str, Any]]:
    db = sqlite3.connect(home / "vaultgate.db")
    try:
        rows = db.execute("SELECT record FROM audit ORDER BY seq").fetchall()
    finally:
        db.close()
    return [json.loads(text)["event"] for (text,) in rows]


def prompt_of(issued: dict[str, Any], language: Language) -> str:
    """The words shown for an audited challenge."""
    turns = [evidence_pb2.HeadTurn.Value(f"HEAD_TURN_{turn}") for turn in issued["turns"]]
    challenge = evidence_pb2.LivenessChallenge(
        turns=turns, max_duration_ms=issued["max_duration_ms"]
    )
    return prompt(challenge, language) + "\n"


def same_event(python: dict[str, Any], rust: dict[str, Any]) -> bool:
    keys = (python.keys() | rust.keys()) - VOLATILE - DRAWN - {"score"}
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

    # The last attempts run under a policy that asks for a challenge the service ignores.
    asking = policy_that_asks(tmp_path)
    attempts = [(*attempt, POLICY) for attempt in SCENARIO]
    attempts += [("general", "ghost", face, asking) for face in ASKED_FACES]
    # Nobody answers these three, so the fourth is not asked.
    attempts += [("general", "phantom", face, asking) for face in ("none", "none", "none", "ana")]
    for level, claim, face, policy in attempts:
        language: Language = "pt" if claim == "phantom" else "en"
        # English is what is shown when no language is given.
        spoken = None if language == "en" else language
        args = attempt_args(level, claim, doors[face], language=spoken)
        python_code = cli.main([*options(python_home, policy), *args])
        python = capsys.readouterr()
        rust = subprocess.run(
            [binary, *options(rust_home, policy), *args],
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
        assert (rust.returncode, rust.stdout) == (python_code, python.out), (args, rust.stderr)
        for home, shown in ((python_home, python.err), (rust_home, rust.stderr)):
            *_, issued, _ = events(home)
            asked = policy is asking and "LOCKED_OUT" not in python.out
            assert (issued["kind"] == "challenge") == asked
            assert shown == (prompt_of(issued, language) if asked else ""), args

    python_events, rust_events = events(python_home), events(rust_home)
    challenges = len(ASKED_FACES) - 1 + 3  # the last one of each is locked out
    assert len(python_events) == len(rust_events) == 1 + len(attempts) + challenges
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


class NobodyAnswers(FaceAtTheDoor):
    """A camera that films until the caller gives up."""

    def record(
        self, station_id: str, challenge: evidence_pb2.LivenessChallenge, stopped: Stopped
    ) -> evidence_pb2.VisionEvidence:
        while not stopped():
            time.sleep(0.01)
        raise CaptureStoppedError("the caller no longer waits for the capture")


def test_stopping_the_process_after_the_prompt_does_not_give_another_challenge(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Both cores share one database, so both see what the other left unanswered."""
    commands: dict[str, list[str | Path]] = {
        "python": [
            sys.executable,
            "-c",
            "from vaultgate.cli import main; raise SystemExit(main())",
        ],
        "rust": [core_binary()],
    }
    assert cli.main([*options(tmp_path), "init"]) == 0
    policy = policy_that_asks(tmp_path)
    server = serve(NobodyAnswers(ANA), host="127.0.0.1", port=0)
    args = [*options(tmp_path, policy), *attempt_args("general", "ana", server.address, timeout=30)]
    try:
        for name in ("python", "rust", "python"):  # the limit of the shipped policy
            with subprocess.Popen(
                [*commands[name], *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            ) as process:
                assert process.stderr is not None
                assert process.stderr.readline().startswith("Liveness check"), name
                process.kill()
        for command in commands.values():
            done = subprocess.run([*command, *args], capture_output=True, text=True, check=False)
            assert (done.returncode, done.stderr) == (1, "")
            assert done.stdout.startswith("DENIED LOCKED_OUT"), done.stdout
        assert [e["kind"] for e in events(tmp_path)] == ["challenge"] * 3 + ["decision"] * 2
        python, rust = (e["detail"] for e in events(tmp_path)[3:])
        assert python == rust
        assert python.startswith("3 challenges unanswered by ana at door-1; the next one at ")

        unlock = ["unlock", "--station", "door-1", "--claim", "ana"]
        assert cli.main([*options(tmp_path), *unlock]) == 0
        assert events(tmp_path)[-1]["unanswered"] == 3
        with subprocess.Popen(
            [*commands["rust"], *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as process:
            assert process.stderr is not None
            assert process.stderr.readline().startswith("Liveness check")
            process.kill()
    finally:
        server.stop(grace=0)
    capsys.readouterr()
    assert cli.main([*options(tmp_path), "audit", "verify"]) == 0


def test_rust_refuses_usage_and_configuration_errors(tmp_path: Path) -> None:
    binary = core_binary()
    cases = [
        ["authenticate", "--station", "door 1", "--level", "general"],
        ["authenticate", "--station", "door-1", "--level", "general", "--claim", "Ana"],
        ["authenticate", "--station", "door-1", "--level", "general"],  # no database
        ["authenticate", "--station", "door-1", "--level", "general", "--language", "fr"],
        ["audit", "verify"],
    ]
    for args in cases:
        result = subprocess.run(
            [binary, *options(tmp_path), *args], capture_output=True, text=True, check=False
        )
        assert result.returncode == 2, (args, result.stdout, result.stderr)
