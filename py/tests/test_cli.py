"""The vaultgate command line, end to end: init, enrol, authenticate over gRPC, verify the audit."""

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest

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


@pytest.mark.parametrize(
    "argv",
    [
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
