"""The reference pipeline behind the VisionService, in-process and as a separate process."""

import json
import queue
import subprocess
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

import cv2
import grpc
import numpy as np
import pytest

from vaultgate.errors import AcquisitionError, ModelUnavailableError
from vaultgate.pipeline.config import load_pipeline_config
from vaultgate.pipeline.evidence_source import PipelineEvidenceSource
from vaultgate.pipeline.factory import build_pipeline
from vaultgate.pipeline.types import Frame
from vaultgate.vision_service import VisionCallError, VisionClient, serve

REPO_ROOT = Path(__file__).resolve().parents[2]


class StaticFrames:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.closed = False

    def read(self) -> Frame:
        if self.error is not None:
            raise self.error
        image = np.full((240, 320, 3), 127, dtype=np.uint8)
        return Frame(image, "frame-xyz", datetime(2026, 11, 16, 9, 30, tzinfo=UTC), "test")

    def discard_buffered(self) -> None:
        """Nothing is buffered."""

    def close(self) -> None:
        self.closed = True


def classic_pipeline() -> object:
    return build_pipeline(
        load_pipeline_config(REPO_ROOT / "config" / "pipeline.classic.yaml"), None
    )


def test_pipeline_evidence_reaches_the_client_with_the_frame_metadata() -> None:
    source = PipelineEvidenceSource(StaticFrames(), classic_pipeline())  # type: ignore[arg-type]
    with (
        serve(source, host="127.0.0.1", port=0) as server,
        VisionClient(server.address, timeout=10) as client,
    ):
        evidence = client.acquire("vault-door-1")
        info = client.get_info()
    assert evidence.face_count == 0
    assert evidence.frame_id == "frame-xyz"
    assert evidence.captured_at.ToDatetime(tzinfo=UTC) == datetime(2026, 11, 16, 9, 30, tzinfo=UTC)
    assert evidence.detector_id == "haar_frontalface_default"
    assert info.model_id == "lbph_r1_n8_g8x8_s96"


@pytest.mark.parametrize(
    "error", [AcquisitionError("camera 0 unplugged"), ModelUnavailableError("model swapped")]
)
def test_unavailable_camera_or_model_surfaces_as_unavailable(error: Exception) -> None:
    source = PipelineEvidenceSource(StaticFrames(error), classic_pipeline())  # type: ignore[arg-type]
    with (
        serve(source, host="127.0.0.1", port=0) as server,
        VisionClient(server.address, timeout=10) as client,
        pytest.raises(VisionCallError) as err,
    ):
        client.acquire("vault-door-1")
    assert err.value.code == grpc.StatusCode.UNAVAILABLE


def _first_line(stream: IO[str], timeout: float = 60) -> str:
    lines: queue.Queue[str] = queue.Queue()
    threading.Thread(target=lambda: lines.put(stream.readline()), daemon=True).start()
    return lines.get(timeout=timeout)


def test_pipeline_service_runs_as_a_separate_process(tmp_path: Path) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    ok, encoded = cv2.imencode(
        ".png", np.random.default_rng(0).integers(0, 256, (240, 320, 3), np.uint8)
    )
    assert ok
    (frames / "noise.png").write_bytes(encoded.tobytes())
    config = tmp_path / "pipeline.yaml"
    config.write_text(
        "schema_version: 1\n"
        f"acquisition: {{kind: directory, path: '{frames.as_posix()}', loop: true}}\n"
        "detector: {kind: haar}\nembedder: {kind: lbph}\n",
        encoding="utf-8",
    )
    command = [sys.executable, "-m", "vaultgate.vision_service", "--source", "pipeline"]
    command += ["--config", str(config), "--port", "0"]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as process:
        try:
            assert process.stdout is not None
            ready = json.loads(_first_line(process.stdout))
            with VisionClient(ready["address"], timeout=10) as client:
                evidence = client.acquire("vault-door-1")
        finally:
            process.terminate()
            process.communicate(timeout=10)
    assert evidence.face_count == 0
    assert evidence.model_id == "lbph_r1_n8_g8x8_s96"
