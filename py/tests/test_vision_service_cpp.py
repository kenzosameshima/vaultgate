"""The C++ vision service (`vaultgate-vision`) honours the same contract as the Python one.

The Python ``VisionClient`` talks to the binary as a black box, over loopback, with
the real pipeline on a file source; the reference service runs the same config for
comparison. The binary comes from ``VAULTGATE_VISION_BIN`` or the CMake build tree.
Without it (or without the pinned models) the tests are skipped, unless
``VAULTGATE_REQUIRE_VISION=1`` (set by ``uv run tasks.py test --only cpp --strict``),
which turns a missing binary or model into a failure.
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any, cast

import cv2
import grpc
import numpy as np
import pytest

from vaultgate.v1 import evidence_pb2, vision_service_pb2, vision_service_pb2_grpc
from vaultgate.vision_service import VisionClient
from vaultgate.vision_service.errors import VisionCallError

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "data" / "models"
STARTUP_TIMEOUT_S = 60
CAPTURES = REPO / "proto" / "testdata" / "liveness_capture.json"


def _missing(message: str) -> None:
    if os.environ.get("VAULTGATE_REQUIRE_VISION") == "1":
        pytest.fail(message)
    pytest.skip(message)


def vision_binary() -> Path:
    name = "vaultgate-vision.exe" if os.name == "nt" else "vaultgate-vision"
    default = (
        REPO / "vision" / "build" / "windows-msvc" / "Release" / name
        if os.name == "nt"
        else REPO / "vision" / "build" / "linux" / name
    )
    path = Path(os.environ.get("VAULTGATE_VISION_BIN", default))
    if not path.is_file():
        _missing(f"no vaultgate-vision binary at {path}; run `uv run tasks.py build-vision`")
    for model in ("face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx"):
        if not (MODELS / model).is_file():
            _missing(f"pinned model {model} missing; run `uv run tasks.py fetch-models`")
    return path


def _first_line(stream: IO[str]) -> str:
    """Read one line from ``stream`` without hanging the test if the child stalls."""
    lines: queue.Queue[str] = queue.Queue()
    threading.Thread(target=lambda: lines.put(stream.readline()), daemon=True).start()
    return lines.get(timeout=STARTUP_TIMEOUT_S)


def file_config(tmp_path: Path, image: Path) -> Path:
    """The modern profile with a file source; the path is quoted as a YAML string."""
    config = tmp_path / "pipeline.yaml"
    config.write_text(
        "schema_version: 1\n"
        f"acquisition: {{kind: file, path: {json.dumps(str(image))}}}\n"
        "detector: {kind: yunet}\n"
        "embedder: {kind: sface}\n",
        encoding="utf-8",
    )
    return config


@pytest.fixture
def pattern_png(tmp_path: Path) -> Path:
    """A textured image with no face in it; no photo is ever committed."""
    rng = np.random.default_rng(7)
    path = tmp_path / "pattern.png"
    cv2.imencode(".png", rng.integers(0, 256, (240, 320, 3), dtype=np.uint8))[1].tofile(path)
    return path


@contextmanager
def running(command: list[str]) -> Iterator[str]:
    """Start a service process and yield the address from its ``listening`` line."""
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO
    ) as process:
        try:
            assert process.stdout is not None
            line = _first_line(process.stdout)
            if not line:
                _, stderr = process.communicate(timeout=10)
                pytest.fail(f"the service exited before listening: {stderr}")
            ready = json.loads(line)
            assert ready["event"] == "listening"
            yield ready["address"]
        finally:
            process.terminate()
            try:
                process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()  # or leaving the ``with`` waits for it forever
                raise


def cpp_command(config: Path, *args: str) -> list[str]:
    return [str(vision_binary()), "--config", str(config), "--port", "0", *args]


def python_command(config: Path) -> list[str]:
    return [
        sys.executable, "-m", "vaultgate.vision_service", "--source", "pipeline",
        "--config", str(config), "--port", "0",
    ]  # fmt: skip


def test_cpp_service_answers_with_evidence_bound_to_the_request(
    tmp_path: Path, pattern_png: Path
) -> None:
    with (
        running(cpp_command(file_config(tmp_path, pattern_png))) as address,
        VisionClient(address, timeout=10) as client,
    ):
        first = client.acquire("vault-door-1")
        second = client.acquire("vault-door-1")
        info = client.get_info()

    # The client already checked that the nonce and the station were echoed.
    assert first.station_id == "vault-door-1"
    assert first.face_count == 0
    assert not first.HasField("bbox")
    assert len(first.embedding) == 0
    assert first.liveness_method == evidence_pb2.LIVENESS_METHOD_NONE
    assert first.HasField("captured_at")
    assert len(first.frame_id) == 32
    assert first.frame_id != second.frame_id
    assert first.challenge_nonce != second.challenge_nonce
    assert info.contract_version == "vaultgate.v1"
    assert info.service_version


def test_cpp_and_python_services_describe_the_same_pipeline(
    tmp_path: Path, pattern_png: Path
) -> None:
    config = file_config(tmp_path, pattern_png)
    observed = {}
    for name, command in (("cpp", cpp_command(config)), ("python", python_command(config))):
        with running(command) as address, VisionClient(address, timeout=10) as client:
            info = client.get_info()
            evidence = client.acquire("vault-door-1")
        observed[name] = (
            info.detector_id,
            info.model_id,
            info.model_version,
            evidence.face_count,
            evidence.detector_id,
            evidence.model_id,
            evidence.model_version,
        )
    assert observed["cpp"] == observed["python"]
    assert observed["cpp"][:3] == ("yunet_2023mar", "sface_2021dec", "0ba9fbfa01b5")


def test_cpp_service_reports_an_unreadable_frame_as_unavailable(tmp_path: Path) -> None:
    with (
        running(cpp_command(file_config(tmp_path, tmp_path / "missing.png"))) as address,
        VisionClient(address, timeout=10) as client,
        pytest.raises(VisionCallError) as err,
    ):
        client.acquire("vault-door-1")
    assert err.value.code == grpc.StatusCode.UNAVAILABLE


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.0.10", "localhost"])  # noqa: S104
def test_cpp_service_refuses_to_listen_outside_loopback(
    tmp_path: Path, pattern_png: Path, host: str
) -> None:
    result = subprocess.run(
        cpp_command(file_config(tmp_path, pattern_png), "--host", host),
        capture_output=True,
        text=True,
        timeout=STARTUP_TIMEOUT_S,
        check=False,
        cwd=REPO,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "loopback" in result.stderr


@pytest.mark.skipif(os.name == "nt", reason="Windows has no SIGTERM to handle")
def test_cpp_service_stops_cleanly_as_soon_as_it_listens(tmp_path: Path, pattern_png: Path) -> None:
    command = cpp_command(file_config(tmp_path, pattern_png))
    for _ in range(10):
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=REPO
        ) as process:
            try:
                assert process.stdout is not None
                assert "listening" in _first_line(process.stdout)
                process.terminate()
                _, stderr = process.communicate(timeout=10)
            finally:
                process.kill()
        assert process.returncode == 0, stderr
        assert "stopped" in stderr.splitlines()[-1]


def test_cpp_service_refuses_the_classic_profile() -> None:
    result = subprocess.run(
        [str(vision_binary()), "--config", str(REPO / "config" / "pipeline.classic.yaml")],
        capture_output=True,
        text=True,
        timeout=STARTUP_TIMEOUT_S,
        check=False,
        cwd=REPO,
    )
    assert result.returncode == 2
    assert "detector.kind" in result.stderr


# --- liveness challenges --------------------------------------------------------------


def _acquire(
    stub: vision_service_pb2_grpc.VisionServiceStub,
    challenge: evidence_pb2.LivenessChallenge | None,
    timeout: float = 20,
) -> evidence_pb2.VisionEvidence:
    request = vision_service_pb2.AcquireRequest(
        challenge_nonce=bytes(32), station_id="vault-door-1", liveness_challenge=challenge
    )
    return stub.Acquire(request, timeout=timeout).evidence


def _status(error: pytest.ExceptionInfo[grpc.RpcError]) -> grpc.StatusCode:
    # gRPC call errors also implement grpc.Call; the type stubs cannot express both.
    return cast("grpc.Call", error.value).code()


def _challenge(max_duration_ms: int, *turns: int) -> evidence_pb2.LivenessChallenge:
    return evidence_pb2.LivenessChallenge(
        turns=[evidence_pb2.HeadTurn.ValueType(t) for t in turns],
        max_duration_ms=max_duration_ms,
    )


def _shape(message: Any) -> dict[str, Any]:
    """The names of the fields set in ``message``, recursively; one entry per distinct item."""
    shape: dict[str, Any] = {}
    for descriptor, value in message.ListFields():
        if descriptor.message_type is None:
            shape[descriptor.name] = None
        elif descriptor.is_repeated:
            shapes = [_shape(item) for item in value]
            shape[descriptor.name] = [s for n, s in enumerate(shapes) if s not in shapes[:n]]
        else:
            shape[descriptor.name] = _shape(value)
    return shape


def test_cpp_service_refuses_malformed_challenges(tmp_path: Path) -> None:
    refused = [r for r in json.loads(CAPTURES.read_text(encoding="utf-8"))["requests"]
               if not r["accepted"]]  # fmt: skip
    assert len(refused) >= 7
    # The camera would fail with UNAVAILABLE, so INVALID_ARGUMENT shows it was not touched.
    config = file_config(tmp_path, tmp_path / "missing.png")
    with (
        running(cpp_command(config)) as address,
        grpc.insecure_channel(address) as channel,
    ):
        stub = vision_service_pb2_grpc.VisionServiceStub(channel)
        for entry in refused:
            with pytest.raises(grpc.RpcError) as err:
                _acquire(stub, _challenge(entry["max_duration_ms"], *entry["turns"]))
            assert _status(err) == grpc.StatusCode.INVALID_ARGUMENT, entry["name"]
        with pytest.raises(grpc.RpcError) as err:
            _acquire(stub, _challenge(500, evidence_pb2.HEAD_TURN_LEFT))
        assert _status(err) == grpc.StatusCode.UNAVAILABLE


def test_cpp_and_python_services_record_traces_of_the_same_structure(
    tmp_path: Path, pattern_png: Path
) -> None:
    config = file_config(tmp_path, pattern_png)
    duration_ms = 1000
    # Real clocks and speeds differ: the capture ends within one frame of its limit.
    slowest_frame_ms = 500
    challenge = _challenge(duration_ms, evidence_pb2.HEAD_TURN_LEFT, evidence_pb2.HEAD_TURN_RIGHT)
    shapes = {}
    for name, command in (("cpp", cpp_command(config)), ("python", python_command(config))):
        with running(command) as address, grpc.insecure_channel(address) as channel:
            evidence = _acquire(vision_service_pb2_grpc.VisionServiceStub(channel), challenge)
        trace = evidence.liveness_trace
        offsets = [frame.offset_ms for frame in trace.frames]
        assert trace.challenge == challenge
        assert offsets[0] == 0
        assert offsets == sorted(set(offsets))
        assert duration_ms - slowest_frame_ms <= offsets[-1] <= duration_ms
        assert {frame.face_count for frame in trace.frames} == {0}
        # The evidence is the last frame, on the wall clock as on the monotonic one.
        elapsed = evidence.captured_at.ToDatetime() - trace.started_at.ToDatetime()
        assert elapsed.total_seconds() * 1000 == pytest.approx(offsets[-1], abs=100)
        assert evidence.face_count == 0
        assert evidence.liveness_method == evidence_pb2.LIVENESS_METHOD_NONE
        assert evidence.liveness_score == 0
        shapes[name] = _shape(evidence)
    assert shapes["cpp"] == shapes["python"]
    # The first frame has offset 0, which is not on the wire; the others only an offset.
    assert shapes["cpp"]["liveness_trace"]["frames"] == [{}, {"offset_ms": None}]


def test_cpp_service_stops_recording_for_a_caller_that_left(
    tmp_path: Path, pattern_png: Path
) -> None:
    with (
        running(cpp_command(file_config(tmp_path, pattern_png))) as address,
        grpc.insecure_channel(address) as channel,
    ):
        stub = vision_service_pb2_grpc.VisionServiceStub(channel)
        _acquire(stub, None)  # the models are warm
        with pytest.raises(grpc.RpcError) as err:
            _acquire(stub, _challenge(15_000, evidence_pb2.HEAD_TURN_LEFT), timeout=0.5)
        assert _status(err) == grpc.StatusCode.DEADLINE_EXCEEDED
        started = time.monotonic()
        evidence = _acquire(stub, None)
        # The abandoned capture had more than 14 s left.
        assert time.monotonic() - started < 5
    assert not evidence.HasField("liveness_trace")
