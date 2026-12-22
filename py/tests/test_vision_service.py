"""VisionService over real loopback TCP: the client sees evidence or a typed failure."""

import socket
import threading
import time
from collections.abc import Callable, Iterator
from concurrent import futures
from typing import cast

import grpc
import pytest

from vaultgate.v1 import evidence_pb2, vision_service_pb2, vision_service_pb2_grpc
from vaultgate.vision_service import (
    AcquisitionError,
    EvidenceSource,
    LoopbackRequiredError,
    RunningServer,
    ServiceStartError,
    SourceInfo,
    StaleEvidenceError,
    SyntheticEvidenceSource,
    VisionCallError,
    VisionClient,
    serve,
)

Serve = Callable[[EvidenceSource], RunningServer]


class FailingSource:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def describe(self) -> SourceInfo:
        return SourceInfo("fake", "fake", "0")

    def acquire(self, station_id: str) -> evidence_pb2.VisionEvidence:
        raise self.error


class BlockedSource:
    """Never answers until released, to exercise the client deadline."""

    def __init__(self) -> None:
        self.release = threading.Event()

    def describe(self) -> SourceInfo:
        return SourceInfo("fake", "fake", "0")

    def acquire(self, station_id: str) -> evidence_pb2.VisionEvidence:
        self.release.wait(timeout=10)
        return evidence_pb2.VisionEvidence(face_count=1)


@pytest.fixture
def serving() -> Iterator[Serve]:
    servers: list[RunningServer] = []

    def start(source: EvidenceSource) -> RunningServer:
        server = serve(source, host="127.0.0.1", port=0)
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.stop(grace=0)


def test_acquire_returns_evidence_bound_to_the_request(serving: Serve) -> None:
    server = serving(SyntheticEvidenceSource())
    with VisionClient(server.address, timeout=5) as client:
        evidence = client.acquire("vault-door-1")

    assert evidence.station_id == "vault-door-1"
    assert len(evidence.challenge_nonce) >= 16
    assert evidence.face_count == 1
    assert evidence.frame_id
    assert evidence.HasField("captured_at")
    assert evidence.model_id == "synthetic"
    assert evidence.liveness_method == evidence_pb2.LIVENESS_METHOD_NONE


def test_each_acquisition_uses_a_fresh_nonce(serving: Serve) -> None:
    server = serving(SyntheticEvidenceSource())
    with VisionClient(server.address, timeout=5) as client:
        first = client.acquire("vault-door-1")
        second = client.acquire("vault-door-1")
    assert first.challenge_nonce != second.challenge_nonce
    assert first.frame_id != second.frame_id


class RecordingSource(SyntheticEvidenceSource):
    """Answers a challenge with it, after ``delay_s``."""

    def __init__(self, delay_s: float) -> None:
        super().__init__()
        self.delay_s = delay_s

    def record(
        self,
        station_id: str,
        challenge: evidence_pb2.LivenessChallenge,
        stopped: Callable[[], bool],
    ) -> evidence_pb2.VisionEvidence:
        time.sleep(self.delay_s)
        evidence = self.acquire(station_id)
        evidence.liveness_trace.challenge.CopyFrom(challenge)
        return evidence


def test_a_challenge_is_sent_and_extends_the_deadline_by_its_duration(serving: Serve) -> None:
    server = serving(RecordingSource(delay_s=0.8))
    challenge = evidence_pb2.LivenessChallenge(
        turns=[evidence_pb2.HEAD_TURN_LEFT, evidence_pb2.HEAD_TURN_RIGHT], max_duration_ms=5000
    )
    with VisionClient(server.address, timeout=0.3) as client:
        evidence = client.acquire("vault-door-1", challenge)
        assert evidence.liveness_trace.challenge == challenge
        assert not client.acquire("vault-door-1").HasField("liveness_trace")

        challenge.max_duration_ms = 100
        with pytest.raises(VisionCallError) as err:
            client.acquire("vault-door-1", challenge)
    assert err.value.code == grpc.StatusCode.DEADLINE_EXCEEDED


def test_get_info_reports_contract_and_models(serving: Serve) -> None:
    server = serving(SyntheticEvidenceSource())
    with VisionClient(server.address, timeout=5) as client:
        info = client.get_info()
    assert info.contract_version == "vaultgate.v1"
    assert info.model_id == "synthetic"
    assert info.detector_id == "synthetic"
    assert info.service_version


# --- failures surface as typed errors (the policy maps them to denials) ---------


def test_camera_failure_surfaces_as_unavailable(serving: Serve) -> None:
    server = serving(FailingSource(AcquisitionError("camera 0 not found")))
    with VisionClient(server.address, timeout=5) as client, pytest.raises(VisionCallError) as err:
        client.acquire("vault-door-1")
    assert err.value.code == grpc.StatusCode.UNAVAILABLE
    assert "camera 0 not found" in str(err.value)


def test_unexpected_failure_is_internal_and_leaks_no_details(serving: Serve) -> None:
    server = serving(FailingSource(RuntimeError(r"C:\secret\models\key.bin")))
    with VisionClient(server.address, timeout=5) as client, pytest.raises(VisionCallError) as err:
        client.acquire("vault-door-1")
    assert err.value.code == grpc.StatusCode.INTERNAL
    assert "secret" not in str(err.value)


def test_slow_service_hits_the_client_deadline(serving: Serve) -> None:
    source = BlockedSource()
    server = serving(source)
    try:
        with (
            VisionClient(server.address, timeout=0.2) as client,
            pytest.raises(VisionCallError) as err,
        ):
            client.acquire("vault-door-1")
    finally:
        source.release.set()
    assert err.value.code == grpc.StatusCode.DEADLINE_EXCEEDED


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


def test_unreachable_service_surfaces_as_unavailable() -> None:
    target = f"127.0.0.1:{_unused_loopback_port()}"
    with VisionClient(target, timeout=1) as client, pytest.raises(VisionCallError) as err:
        client.acquire("vault-door-1")
    assert err.value.code in {grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED}


# --- evidence must belong to the request ---------------------------------------


class TamperingServicer(vision_service_pb2_grpc.VisionServiceServicer):
    """A misbehaving service that returns evidence not bound to the request."""

    def __init__(self, mode: str) -> None:
        self.mode = mode

    def Acquire(  # noqa: N802
        self, request: vision_service_pb2.AcquireRequest, context: grpc.ServicerContext
    ) -> vision_service_pb2.AcquireResponse:
        if self.mode == "missing":
            return vision_service_pb2.AcquireResponse()
        evidence = evidence_pb2.VisionEvidence(
            challenge_nonce=request.challenge_nonce, station_id=request.station_id, face_count=1
        )
        if self.mode == "foreign-nonce":
            evidence.challenge_nonce = bytes(len(request.challenge_nonce))
        elif self.mode == "other-station":
            evidence.station_id = "vault-door-2"
        return vision_service_pb2.AcquireResponse(evidence=evidence)

    def GetInfo(  # noqa: N802
        self, request: vision_service_pb2.GetInfoRequest, context: grpc.ServicerContext
    ) -> vision_service_pb2.GetInfoResponse:
        context.abort(grpc.StatusCode.UNIMPLEMENTED, "not used by these tests")


@pytest.fixture
def tampering() -> Iterator[Callable[[str], str]]:
    servers: list[grpc.Server] = []

    def start(mode: str) -> str:
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        vision_service_pb2_grpc.add_VisionServiceServicer_to_server(TamperingServicer(mode), server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        servers.append(server)
        return f"127.0.0.1:{port}"

    yield start
    for server in servers:
        server.stop(0).wait()


@pytest.mark.parametrize("mode", ["foreign-nonce", "other-station", "missing"])
def test_client_rejects_evidence_not_bound_to_the_request(
    tampering: Callable[[str], str], mode: str
) -> None:
    with VisionClient(tampering(mode), timeout=5) as client, pytest.raises(StaleEvidenceError):
        client.acquire("vault-door-1")


@pytest.mark.parametrize(
    "nonce", [b"", b"short", bytes(15), bytes(65)], ids=["empty", "5B", "15B", "65B"]
)
def test_service_rejects_nonces_outside_16_to_64_bytes(serving: Serve, nonce: bytes) -> None:
    server = serving(SyntheticEvidenceSource())
    request = vision_service_pb2.AcquireRequest(challenge_nonce=nonce, station_id="vault-door-1")
    with grpc.insecure_channel(server.address) as channel:
        stub = vision_service_pb2_grpc.VisionServiceStub(channel)
        with pytest.raises(grpc.RpcError) as err:
            stub.Acquire(request, timeout=5)
    # gRPC call errors also implement grpc.Call; the type stubs cannot express both.
    status = cast("grpc.Call", err.value)
    assert status.code() == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize(
    "station_id",
    ["", "door 1", "../etc", "-door", "d" * 65],
    ids=["empty", "space", "path", "leading-dash", "65-chars"],
)
def test_service_rejects_malformed_station_ids(serving: Serve, station_id: str) -> None:
    server = serving(SyntheticEvidenceSource())
    with VisionClient(server.address, timeout=5) as client, pytest.raises(VisionCallError) as err:
        client.acquire(station_id)
    assert err.value.code == grpc.StatusCode.INVALID_ARGUMENT


# --- loopback only -----------------------------------------------------------


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.0.10", "localhost", "example.org"])  # noqa: S104
def test_serve_refuses_hosts_outside_loopback(host: str) -> None:
    with pytest.raises(LoopbackRequiredError):
        serve(SyntheticEvidenceSource(), host=host, port=0)


@pytest.mark.parametrize("target", ["10.0.0.5:50051", "[::]:50051", "localhost:50051", "vision"])
def test_client_refuses_targets_outside_loopback(target: str) -> None:
    with pytest.raises(LoopbackRequiredError):
        VisionClient(target)


def test_serve_refuses_a_port_that_is_already_taken(serving: Serve) -> None:
    first = serving(SyntheticEvidenceSource())
    with pytest.raises(ServiceStartError):
        serve(SyntheticEvidenceSource(), host="127.0.0.1", port=first.port)
