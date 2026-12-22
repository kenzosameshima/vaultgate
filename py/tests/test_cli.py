"""The vaultgate command line, end to end: init, enrol, authenticate over gRPC, verify the audit."""

import io
import json
import re
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from vaultgate import cli
from vaultgate.database import connect
from vaultgate.pipeline.classification import Metric
from vaultgate.pipeline.config import PipelineConfig
from vaultgate.pipeline.pipeline import FacePipeline
from vaultgate.pipeline.preprocessing import ALIGNMENT_TEMPLATE_112
from vaultgate.pipeline.types import BoundingBox, Detection, Embedding, FaceCrop, Landmarks
from vaultgate.v1 import evidence_pb2
from vaultgate.vision_service import RunningServer, SourceInfo, serve

REPO = Path(__file__).resolve().parents[2]
# The shipped technique, so the shipped thresholds and policy apply.
MODEL, DETECTOR = "sface_2021dec", "yunet_2023mar"
ANA = [0.6, 0.8, 0.0, 0.0]
STRANGER = [0.0, 0.0, 0.6, 0.8]


def frontal(box: BoundingBox) -> Landmarks:
    scale = box.width / 112
    return Landmarks(*[(box.x + x * scale, box.y + y * scale) for x, y in ALIGNMENT_TEMPLATE_112])


class FakeDetector:
    detector_id = DETECTOR
    reports_landmarks = True

    def __init__(self, faces: int) -> None:
        self.faces = faces

    def detect(self, image: np.ndarray) -> list[Detection]:
        box = BoundingBox(60, 40, 120, 140)
        return [Detection(box, 0.99, frontal(box))] * self.faces


class FakeEmbedder:
    model_id = MODEL
    model_version = "test"
    metric = Metric.COSINE_SIMILARITY

    def embed(self, face: FaceCrop) -> Embedding:
        return np.array(ANA, dtype=np.float32)


class FaceAtTheDoor:
    """A vision service source that always sees the same face, well lit and frontal."""

    def __init__(self, embedding: list[float]) -> None:
        self.embedding = embedding

    def describe(self) -> SourceInfo:
        return SourceInfo(DETECTOR, MODEL, "test")

    def acquire(self, station_id: str) -> evidence_pb2.VisionEvidence:
        return evidence_pb2.VisionEvidence(
            face_count=1,
            embedding=self.embedding,
            model_id=MODEL,
            model_version="test",
            detector_id=DETECTOR,
            quality=evidence_pb2.QualityMetrics(
                sharpness=150, brightness=120, contrast=45, face_size_px=140,
                yaw_deg=0, pitch_deg=0, roll_deg=0,
            ),
            liveness_method=evidence_pb2.LIVENESS_METHOD_NONE,
        )  # fmt: skip


@pytest.fixture
def home(tmp_path: Path) -> list[str]:
    return [
        "--db", str(tmp_path / "db" / "vaultgate.db"),
        "--key", str(tmp_path / "keys" / "templates.key"),
        "--policy", str(REPO / "config" / "policy.yaml"),
        "--thresholds", str(REPO / "config" / "thresholds.yaml"),
    ]  # fmt: skip


@pytest.fixture
def images(tmp_path: Path) -> Path:
    folder = tmp_path / "ana"
    folder.mkdir()
    rng = np.random.default_rng(3)
    for n in range(3):
        image = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        cv2.imencode(".png", image)[1].tofile(folder / f"{n}.png")
    return folder


def fake_pipeline(monkeypatch: pytest.MonkeyPatch, faces: int = 1) -> None:
    def build(config: PipelineConfig, models: object) -> FacePipeline:
        return FacePipeline(detector=FakeDetector(faces), embedder=FakeEmbedder())

    monkeypatch.setattr(cli, "build_pipeline", build)


@pytest.fixture
def door() -> Iterator[list[RunningServer]]:
    servers: list[RunningServer] = []
    yield servers
    for server in servers:
        server.stop(grace=0)


def vision(door: list[RunningServer], embedding: list[float]) -> str:
    door.append(serve(FaceAtTheDoor(embedding), host="127.0.0.1", port=0))
    return door[-1].address


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_init_creates_the_key_once(
    capsys: pytest.CaptureFixture[str], home: list[str], tmp_path: Path
) -> None:
    code, out, _ = run(capsys, *home, "init")
    assert code == 0
    assert "created" in out
    key = (tmp_path / "keys" / "templates.key").read_bytes()

    code, out, _ = run(capsys, *home, "init")
    assert code == 0
    assert "kept" in out
    assert (tmp_path / "keys" / "templates.key").read_bytes() == key


def test_commands_need_an_initialized_vault(
    capsys: pytest.CaptureFixture[str], home: list[str]
) -> None:
    code, _, err = run(capsys, *home, "audit", "verify")
    assert code == 2
    assert "vaultgate init" in err


def test_enrol_then_authenticate_then_verify(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    home: list[str],
    images: Path,
    door: list[RunningServer],
) -> None:
    fake_pipeline(monkeypatch)
    assert run(capsys, *home, "init")[0] == 0

    code, out, _ = run(
        capsys, *home, "enrol", "ana", "--clearance", "general",
        "--images", str(images), "--samples", "2",
    )  # fmt: skip
    assert code == 0
    assert "enrolled ana (general) with 2 templates" in out

    code, out, _ = run(
        capsys, *home, "authenticate", "--station", "door-1", "--level", "general",
        "--vision", vision(door, ANA),
    )  # fmt: skip
    assert code == 0
    assert out.startswith("GRANTED ana (general)")

    code, out, _ = run(
        capsys, *home, "authenticate", "--station", "door-1", "--level", "general",
        "--vision", vision(door, STRANGER),
    )  # fmt: skip
    assert code == 1
    assert out.startswith("DENIED NO_MATCH")

    code, out, _ = run(capsys, *home, "audit", "verify")
    assert code == 0
    assert "intact: 3 records" in out


def test_levels_that_require_liveness_deny_today(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    home: list[str],
    images: Path,
    door: list[RunningServer],
) -> None:
    fake_pipeline(monkeypatch)
    run(capsys, *home, "init")
    run(capsys, *home, "enrol", "ana", "--clearance", "minister", "--images", str(images))

    code, out, _ = run(
        capsys, *home, "authenticate", "--station", "door-1", "--level", "minister",
        "--claim", "ana", "--vision", vision(door, ANA),
    )  # fmt: skip
    assert code == 1
    assert out.startswith("DENIED LIVENESS_FAILED")


@pytest.fixture
def asks_at_level_1(home: list[str], tmp_path: Path) -> list[str]:
    """The options with a test-only policy: calibrated, and level 1 asks for the challenge."""
    path = Path(home[home.index("--policy") + 1])
    policy = yaml.safe_load(path.read_text(encoding="utf-8"))
    policy["liveness"]["status"] = "calibrated"
    policy["levels"]["general"]["liveness"] = "required"
    changed = tmp_path / "policy.yaml"
    changed.write_text(yaml.safe_dump(policy), encoding="utf-8")
    return [str(changed) if option == str(path) else option for option in home]


def test_the_turns_are_shown_on_stderr_and_stdout_keeps_its_line(
    capsys: pytest.CaptureFixture[str],
    with_ana: list[str],
    asks_at_level_1: list[str],
    door: list[RunningServer],
    tmp_path: Path,
) -> None:
    attempt = ["authenticate", "--station", "door-1", "--level", "general", "--vision"]
    address = vision(door, ANA)
    assert run(capsys, *with_ana, *attempt, address)[2] == ""  # the shipped policy asks nothing

    code, out, err = run(capsys, *asks_at_level_1, *attempt, address)
    # This source records no trace, so the challenge is not met.
    assert (code, out) == (1, "DENIED LIVENESS_FAILED; audit record 4\n")
    db = connect(tmp_path / "db" / "vaultgate.db")
    try:
        (record,) = db.execute("SELECT record FROM audit WHERE seq = 3").fetchone()
    finally:
        db.close()
    turns = json.loads(record)["event"]["turns"]
    shown = re.findall(r"^  (\d)\. to your own (left|right)$", err, re.MULTILINE)
    assert shown == [(str(n), turn.lower()) for n, turn in enumerate(turns, start=1)]
    assert len(shown) == 3


def test_an_unreachable_vision_service_denies(
    capsys: pytest.CaptureFixture[str], home: list[str]
) -> None:
    run(capsys, *home, "init")
    code, out, _ = run(
        capsys, *home, "authenticate", "--station", "door-1", "--level", "general",
        "--vision", "127.0.0.1:9", "--timeout", "0.5",
    )  # fmt: skip
    assert code == 1
    assert out.startswith("DENIED VISION_UNAVAILABLE")


def test_enrolment_without_enough_usable_faces_stores_nothing(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    home: list[str],
    images: Path,
    tmp_path: Path,
) -> None:
    fake_pipeline(monkeypatch, faces=2)
    run(capsys, *home, "init")

    code, _, err = run(
        capsys, *home, "enrol", "ana", "--clearance", "general", "--images", str(images)
    )
    assert code == 1
    assert "2 faces" in err
    assert "nothing enrolled" in err
    db = connect(tmp_path / "db" / "vaultgate.db")
    try:
        assert db.execute("SELECT COUNT(*) FROM users").fetchone() == (0,)
    finally:
        db.close()


def test_a_tampered_audit_log_is_reported(
    capsys: pytest.CaptureFixture[str], home: list[str], tmp_path: Path
) -> None:
    run(capsys, *home, "init")
    run(
        capsys, *home, "authenticate", "--station", "door-1", "--level", "general",
        "--vision", "127.0.0.1:9", "--timeout", "0.5",
    )  # fmt: skip
    db = connect(tmp_path / "db" / "vaultgate.db")
    try:
        db.execute("UPDATE audit SET record = replace(record, 'false', 'true')")
    finally:
        db.close()

    code, out, _ = run(capsys, *home, "audit", "verify")
    assert code == 1
    assert "broken at record 1" in out


@pytest.fixture
def with_ana(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    home: list[str],
    images: Path,
) -> list[str]:
    """An initialized vault with ana enrolled."""
    fake_pipeline(monkeypatch)
    run(capsys, *home, "init")
    enrol = ["enrol", "ana", "--clearance", "general", "--images", str(images)]
    assert run(capsys, *home, *enrol)[0] == 0
    return home


def answer(monkeypatch: pytest.MonkeyPatch, text: str, tty: bool) -> None:
    """Give ``text`` on standard input, from a terminal or not."""
    stdin = io.StringIO(text)
    monkeypatch.setattr(stdin, "isatty", lambda: tty)
    monkeypatch.setattr("sys.stdin", stdin)


def test_remove_erases_a_user_and_needs_no_key(
    capsys: pytest.CaptureFixture[str], with_ana: list[str], tmp_path: Path
) -> None:
    (tmp_path / "keys" / "templates.key").unlink()  # erasure must work even if the key is lost

    code, out, _ = run(capsys, *with_ana, "remove", "ana", "--yes")
    assert code == 0
    assert out == "removed ana and 3 templates; audit record 2\n"

    code, _, err = run(capsys, *with_ana, "remove", "ana", "--yes")
    assert code == 2
    assert "ana is not enrolled" in err
    assert "intact: 2 records" in run(capsys, *with_ana, "audit", "verify")[1]


@pytest.mark.parametrize(
    ("stdin", "code"),
    [(("ana\n", True), 0), (("yes\n", True), 1), (("", True), 1), (("ana\n", False), 2)],
)
def test_remove_asks_for_the_user_id_at_a_terminal_only(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    with_ana: list[str],
    stdin: tuple[str, bool],
    code: int,
) -> None:
    answer(monkeypatch, *stdin)
    got, _, err = run(capsys, *with_ana, "remove", "ana")
    assert got == code
    assert ("nothing removed" in err) == (code == 1)
    assert ("--yes" in err) == (code == 2)

    records = 2 if code == 0 else 1
    assert f"intact: {records} records" in run(capsys, *with_ana, "audit", "verify")[1]


@pytest.mark.parametrize(("claim", "failures"), [("ana", 3), (None, 10)])
def test_unlock_lets_the_next_attempt_through(
    capsys: pytest.CaptureFixture[str],
    with_ana: list[str],
    door: list[RunningServer],
    claim: str | None,
    failures: int,
) -> None:
    claimed = ["--claim", claim] if claim else []
    key = claimed or ["--anonymous"]
    attempt = ["authenticate", "--station", "door-1", "--level", "general", *claimed, "--vision"]
    stranger, ana = vision(door, STRANGER), vision(door, ANA)
    for _ in range(failures):
        assert run(capsys, *with_ana, *attempt, stranger)[1].startswith("DENIED NO_MATCH")
    assert run(capsys, *with_ana, *attempt, ana)[1].startswith("DENIED LOCKED_OUT")

    code, out, _ = run(capsys, *with_ana, "unlock", "--station", "door-1", *key)
    assert code == 0
    who = claim or "unclaimed attempts"
    assert out == f"unlocked {who} at door-1; audit record {failures + 3}\n"
    assert run(capsys, *with_ana, *attempt, ana)[0] == 0

    code, _, err = run(capsys, *with_ana, "unlock", "--station", "door-1", *key)
    assert code == 2
    assert f"no failures recorded for {who} at door-1" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["unlock", "--station", "door-1"],  # never everything at once
        ["unlock", "--claim", "ana"],
        ["unlock", "--station", "door-1", "--claim", "ana", "--anonymous"],
        ["unlock", "--station", "door-1", "--claim", "*"],
        ["remove", "Ana", "--yes"],
        ["authenticate", "--station", "door 1", "--level", "general"],
        ["authenticate", "--station", "door-1", "--level", "4"],
        ["authenticate", "--station", "door-1", "--level", "general", "--claim", "Ana"],
        ["enrol", "Ana", "--clearance", "general"],
    ],
)
def test_malformed_arguments_are_usage_errors(home: list[str], argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        cli.main([*home, *argv])
    assert exited.value.code == 2
