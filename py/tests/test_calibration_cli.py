"""The whole protocol through its commands, with a scripted service and with both real ones.

The real services read a drawn face from a file, over and over: no camera, no person. A face
that never turns is refused, so these runs say nothing about the check itself.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest

import drawn_faces
from calibration_fixtures import REPO, START, ScriptedClient, performed
from test_end_to_end import save
from test_vision_service_cpp import cpp_command, file_config, python_command, running
from vaultgate.evaluation.calibration import __main__ as cli
from vaultgate.evaluation.calibration.consent import CAPTURES, PHOTOS, text
from vaultgate.evaluation.calibration.store import Store
from vaultgate.v1 import evidence_pb2

PROTOCOL = REPO / "docs" / "liveness-calibration.md"
CONDITIONS = ("--distance", "normal", "--light", "even", "--glasses", "none")
IMAGE_MARKS = (b"\x89PNG", b"\xff\xd8\xff", b"RIFF", b"ftyp")


@pytest.fixture
def run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> Callable[..., tuple[int, str]]:
    """Run one command on a store of its own; ``typed`` answers every question."""

    def command(*args: str, typed: str = "") -> tuple[int, str]:
        monkeypatch.setattr("builtins.input", lambda _: typed)
        status = cli.main(["--store", str(tmp_path / "store"), *args])
        printed = capsys.readouterr()
        return status, printed.out + printed.err

    return command


def code_in(printed: str) -> str:
    found = re.search(r"code: ([a-z0-9]{8})", printed)
    assert found is not None
    return found[1]


def simulated_client(monkeypatch: pytest.MonkeyPatch) -> ScriptedClient:
    """In place of the connection: every challenge is answered by a simulated performance."""

    def answer(challenge: evidence_pb2.LivenessChallenge) -> evidence_pb2.VisionEvidence:
        evidence = performed("angle_deg", challenge, len(client.asked), 30)
        # The simulation has a clock of its own; the tool uses the one of the machine.
        started = evidence.liveness_trace.started_at.ToDatetime()
        lasted = evidence.captured_at.ToDatetime() - started
        evidence.liveness_trace.started_at.GetCurrentTime()
        now = evidence.liveness_trace.started_at.ToDatetime()
        evidence.captured_at.FromDatetime(now + lasted)
        evidence.model_id = evidence.model_version = ""
        return evidence

    client = ScriptedClient(answer)
    monkeypatch.setattr(cli, "connect", lambda _: client)
    return client


def test_the_protocol_from_the_check_to_the_erasure(
    run: Callable[..., tuple[int, str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = simulated_client(monkeypatch)
    shipped = (REPO / "config" / "policy.yaml").read_bytes()
    service = ("--service", "python")

    status, shown = run("check", "--camera", "none", *service, "--simulated")
    assert (status, "SIMULATED" in shown) == (0, True)
    assert text(CAPTURES, "pt") in run("join", "--language", "pt")[1]
    assert run("join", typed="no")[0] == 1
    code = code_in(run("join", "--language", "pt", typed="sim")[1])
    recorded = len(client.asked)
    status, shown = run("record", code, "flat-print", *service, *CONDITIONS)
    assert (status, len(client.asked)) == (1, recorded)
    assert "did not agree" in shown
    status, shown = run("photos", code, typed="yes")
    assert (status, text(PHOTOS, "en") in shown) == (0, True)
    assert run("record", code, "flat-print", *service, *CONDITIONS)[0] == 0
    status, shown = run("record", code, "genuine", *service, *CONDITIONS, "--captures", "3")
    assert (status, len(client.asked)) == (0, recorded + 4)
    assert "SIMULATED" in shown
    assert "Turn your head" in shown
    assert run("discard", "4", "interrupted")[0] == 0
    options = (*service, *CONDITIONS, "--language", "pt")
    status, shown = run("record", code, "genuine", *options)
    assert (status, "Vire a cabeça" in shown, "Turn your head" in shown) == (0, True, False)
    assert run("discard", "5", "interrupted")[0] == 0

    status, shown = run("analyse")
    assert status == 0
    report = (tmp_path / "store" / "report.md").read_text("utf-8")
    assert report in shown
    assert "SIMULATED" in report
    assert "2 of 2" in report
    assert code not in report
    assert (REPO / "config" / "policy.yaml").read_bytes() == shipped

    status, shown = run("erase", code)
    assert (status, "5 captures" in shown, "photos" in shown) == (0, True, True)
    assert run("analyse")[0] == 1
    assert run("erase", code)[0] == 1


def test_erasing_the_expired_and_everybody(
    run: Callable[..., tuple[int, str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    simulated_client(monkeypatch)
    run("check", "--camera", "none", "--service", "python", "--simulated")
    old, recent = (code_in(run("join", typed="yes")[1]) for _ in range(2))
    path = tmp_path / "store" / "participants" / f"{old}.json"
    saved = json.loads(path.read_text("utf-8"))
    saved["consents"][0]["at"] = START.replace(year=2020).isoformat()
    path.write_text(json.dumps(saved), "utf-8")
    assert "erase --expired" in run("analyse")[1]
    assert run("erase", "--expired")[0] == 0
    store = Store.open(tmp_path / "store")
    assert [p.code for p in store.participants()] == [recent]
    assert run("erase", "--all")[0] == 0
    assert store.participants() == []


def test_errors_are_reported_without_a_traceback(run: Callable[..., tuple[int, str]]) -> None:
    status, shown = run("join", typed="yes")
    assert (status, shown.count("\n")) == (1, 1)
    # Nobody listens there.
    status, shown = run("check", "--camera", "x", "--service", "cpp", "--address", "127.0.0.1:1")
    assert (status, "error: " in shown) == (1, True)
    status, shown = run("check", "--camera", "x", "--service", "cpp", "--address", "10.0.0.1:1")
    assert (status, "error: " in shown) == (1, True)


def test_leaving_in_the_middle_stores_nothing(
    run: Callable[..., tuple[int, str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = simulated_client(monkeypatch)
    run("check", "--camera", "none", "--service", "python", "--simulated")
    code = code_in(run("join", typed="yes")[1])
    monkeypatch.setattr(client, "acquire", interrupted)
    status, shown = run("record", code, "genuine", "--service", "python", *CONDITIONS)
    assert (status, "stopped" in shown) == (1, True)
    assert Store.open(tmp_path / "store").captures() == []


def interrupted(*_: object) -> None:
    raise KeyboardInterrupt


@pytest.mark.parametrize("service", ["cpp", "python"])
def test_with_a_real_service_reading_a_drawn_face(
    run: Callable[..., tuple[int, str]], tmp_path: Path, service: str
) -> None:
    image = tmp_path / "face.png"
    save(image, drawn_faces.draw(drawn_faces.ANA, seed=100))
    policy = tmp_path / "policy.yaml"
    shipped = (REPO / "config" / "policy.yaml").read_text("utf-8")
    assert shipped.count("max_duration_ms: 10000") == 1
    policy.write_text(shipped.replace("max_duration_ms: 10000", "max_duration_ms: 1500"), "utf-8")
    config = file_config(tmp_path, image)
    command = cpp_command(config) if service == "cpp" else python_command(config)
    with running(command) as address:
        options = ("--service", service, "--address", address)
        short = ("--policy", str(policy))
        status, shown = run(
            *short, "check", "--camera", "drawn", *options, "--simulated", "--seconds", "1"
        )
        assert status == 0, shown
        code = code_in(run("join", typed="yes")[1])
        status, shown = run(*short, "record", code, "genuine", *options, *CONDITIONS)
        assert status == 0, shown

    (capture,) = Store.open(tmp_path / "store").captures()
    assert capture.setup.detector_id == "yunet_2023mar"
    assert capture.trace is not None
    assert capture.quality is not None
    frames = capture.trace.frames
    assert len(frames) > 10
    assert all(frame.face_count == 1 and frame.landmarks for frame in frames)
    assert capture.trace.ends_in_matched
    assert frames[0].similarity == pytest.approx(1, abs=0.01)
    for path in (tmp_path / "store").rglob("*"):
        if path.is_file():
            assert path.suffix == ".json"
            assert not any(mark in path.read_bytes() for mark in IMAGE_MARKS)

    status, report = run(*short, "analyse")
    assert status == 0, report
    # It never turned.
    assert "the turns are not the ones of the challenge (1)" in report
    assert "0 of 1" in report
    assert "SIMULATED" in report


def test_the_protocol_shows_the_texts_people_agree_to() -> None:
    protocol = PROTOCOL.read_text("utf-8")
    for topic in (CAPTURES, PHOTOS):
        for language in ("pt", "en"):
            assert text(topic, language) in protocol


def test_every_command_of_the_protocol_exists() -> None:
    protocol = PROTOCOL.read_text("utf-8")
    prefix = "uv run python -m vaultgate.evaluation.calibration "
    commands = [line.removeprefix(prefix) for line in protocol.splitlines() if prefix in line]
    assert {c.split()[0] for c in commands} >= {"check", "join", "photos", "record", "analyse"}
    for command in commands:
        words = re.sub(r"\bCODE2?\b", "bcdfghjk", command).split('"')
        # What is between quotes is one argument.
        args = [a for n, w in enumerate(words) for a in ([w] if n % 2 else w.split())]
        cli.parser().parse_args(args)
