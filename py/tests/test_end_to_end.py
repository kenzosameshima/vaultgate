"""End to end with the real models: frame -> vision service -> decision core -> audit record.

Every combination of vision service (C++ or Python) and decision core (Rust or Python)
runs the same scenario from copies of one enrolled database. All four must print the
expected lines with the expected exit status and write equivalent audit records. The
faces are drawn (``drawn_faces``), so nothing here says how accurate the models are.

Needs both binaries and the pinned models. Without them the test is skipped, unless
``VAULTGATE_REQUIRE_VISION=1`` and ``VAULTGATE_REQUIRE_CORE=1`` (set by
``uv run tasks.py test --only cpp --strict``) turn that into a failure.
"""

import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import drawn_faces
from test_differential import (
    VOLATILE,
    attempt_args,
    core_binary,
    events,
    options,
    policy_that_asks,
    prompt_of,
)
from test_vision_service_cpp import (
    MODELS,
    REPO,
    cpp_command,
    file_config,
    python_command,
    running,
)
from vaultgate import cli

# The implementations agree on scores to about 4e-4 on LFW (docs/parity.md).
SCORE_TOLERANCE = 1e-3

ANA = drawn_faces.draw(drawn_faces.ANA, seed=100)
STRANGER = drawn_faces.draw(drawn_faces.STRANGER, seed=100)
EMPTY = np.random.default_rng(7).integers(0, 256, (240, 320, 3), dtype=np.uint8)

# (level, claim, what the camera sees or None for a broken camera, expected answer)
SCENARIO: list[tuple[str, str | None, np.ndarray | None, str]] = [
    ("general", None, ANA, "GRANTED ana (general)"),
    ("general", "ana", ANA, "GRANTED ana (general)"),
    ("general", None, STRANGER, "DENIED NO_MATCH"),
    ("general", "ana", STRANGER, "DENIED NO_MATCH"),
    ("general", None, np.hstack([ANA, STRANGER]), "DENIED MULTIPLE_FACES"),
    ("general", None, EMPTY, "DENIED NO_FACE"),
    ("general", None, cv2.GaussianBlur(ANA, (0, 0), 3), "DENIED LOW_QUALITY"),
    ("director", None, ANA, "DENIED LIVENESS_FAILED"),
    ("minister", None, ANA, "DENIED CLAIM_REQUIRED"),
    ("minister", "ana", ANA, "DENIED LIVENESS_FAILED"),
    ("general", None, None, "DENIED VISION_UNAVAILABLE"),
]

LOW_QUALITY = [answer for *_, answer in SCENARIO].index("DENIED LOW_QUALITY")


def save(path: Path, image: np.ndarray) -> None:
    cv2.imencode(".png", image)[1].tofile(path)


def comparable(event: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in event.items() if k not in VOLATILE and k != "score"}


def same_score(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a == b
    return math.isclose(a, b, abs_tol=SCORE_TOLERANCE)


def refuses_a_face_that_does_not_turn(
    core: Path, address: str, folder: Path, service: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both cores, under a policy that asks: the enrolled face matches but never turns."""
    # Short, and tolerant of a slow machine, so that only the missing turns can fail.
    policy = policy_that_asks(folder, max_duration_ms=1500, max_frame_gap_ms=1500)
    args = attempt_args("general", "ana", address, timeout=10)
    for name in ("rust", "python"):
        home = folder / f"{service}-{name}-asked"
        before = len(events(home))
        if name == "rust":
            rust = subprocess.run(
                [core, *options(home, policy), *args], capture_output=True, text=True, check=False
            )
            code, out, err = rust.returncode, rust.stdout, rust.stderr
        else:
            code = cli.main([*options(home, policy), *args])
            out, err = capsys.readouterr()
        issued, decided = events(home)[before:]
        assert (code, out) == (1, f"DENIED LIVENESS_FAILED; audit record {before + 2}\n"), err
        assert (issued["kind"], len(issued["turns"])) == ("challenge", 3), (service, name)
        assert err == prompt_of(issued, "en")
        assert issued["request_id"] == decided["request_id"]
        # The service recorded a trace of the challenge that was sent, and nothing else failed.
        assert decided["detail"] == "the turns are not the ones of the challenge", (service, name)


def test_every_vision_service_and_core_answer_alike(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    core = core_binary()
    camera = tmp_path / "camera.png"
    config = file_config(tmp_path, camera)
    services = {"cpp": cpp_command(config), "python": python_command(config)}

    enrolled = tmp_path / "enrolled"
    photos = tmp_path / "ana"
    photos.mkdir()
    for seed in range(3):
        save(photos / f"{seed}.png", drawn_faces.draw(drawn_faces.ANA, seed))
    assert cli.main([*options(enrolled), "init"]) == 0
    enrol = ["enrol", "ana", "--clearance", "general", "--images", str(photos)]
    enrol += ["--config", str(config), "--models-dir", str(MODELS)]
    enrol += ["--models", str(REPO / "config" / "models.yaml")]
    assert cli.main([*options(enrolled), *enrol]) == 0
    capsys.readouterr()

    histories: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for service, command in services.items():
        homes = {name: tmp_path / f"{service}-{name}" for name in ("rust", "python")}
        for home in homes.values():
            shutil.copytree(enrolled, home)
        with running(command) as address:
            for number, (level, claim, seen, answer) in enumerate(SCENARIO, start=2):
                if seen is None:
                    camera.unlink()
                else:
                    save(camera, seen)
                args = attempt_args(level, claim, address, timeout=10)
                expected = (0 if answer.startswith("GRANTED") else 1, answer)

                rust = subprocess.run(
                    [core, *options(homes["rust"]), *args],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                printed, _, record = rust.stdout.strip().partition("; ")
                assert (rust.returncode, printed) == expected, (service, args, rust.stderr)
                assert record == f"audit record {number}"

                code = cli.main([*options(homes["python"]), *args])
                python = capsys.readouterr()
                assert (code, python.out) == (rust.returncode, rust.stdout), args
                # The shipped policy asks nobody for a challenge.
                assert (rust.stderr, python.err) == ("", ""), args

            for name, home in homes.items():
                shutil.copytree(home, tmp_path / f"{service}-{name}-asked")
            save(camera, ANA)
            refuses_a_face_that_does_not_turn(core, address, tmp_path, service, capsys)
        for name, home in homes.items():
            histories[service, name] = events(home)

    reference = histories["python", "python"]
    # One enrolment and one decision per attempt: no challenge.
    assert [e["kind"] for e in reference] == ["enrolment"] + ["decision"] * len(SCENARIO)
    for combination, history in histories.items():
        # The free text differs, but the gate must refuse the blur, not another metric.
        blurred = history[1 + LOW_QUALITY]
        assert blurred["detail"].startswith("blurred"), (combination, blurred)
        assert [comparable(e) for e in history] == [comparable(e) for e in reference], combination
        for ours, theirs in zip(history, reference, strict=True):
            assert same_score(ours.get("score"), theirs.get("score")), (combination, ours, theirs)
