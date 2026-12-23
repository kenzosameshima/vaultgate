"""The pace of a camera, a service and a detector together, measured through the challenge path.

Nobody has to be in view: without a face the service records for the whole time allowed.
Only the times of the frames are looked at, whatever the camera sees.
"""

from collections.abc import Sequence
from itertools import pairwise, takewhile
from typing import Protocol

import numpy as np

from vaultgate.evaluation.calibration.store import Check, Service, Setup, StoreError
from vaultgate.policy.config import LivenessPolicy, PolicyConfig
from vaultgate.v1 import evidence_pb2, vision_service_pb2

STATION = "calibration"
# What a turn at 60 degrees per second needs in docs/liveness-evaluation.md.
REQUIRED_FPS = 10
# A new frame arrives one camera interval after the last one, and one from the queue as soon
# as the previous was analysed. A gap below this share of the usual one is not a new frame.
QUEUED_SHARE = 0.5
MIN_GAPS = 10


class Client(Protocol):
    """What the tools use of ``VisionClient``."""

    def get_info(self) -> vision_service_pb2.GetInfoResponse: ...

    def acquire(
        self, station_id: str, challenge: evidence_pb2.LivenessChallenge | None = None
    ) -> evidence_pb2.VisionEvidence: ...

    def close(self) -> None: ...


def setup_of(client: Client, camera: str, service: Service) -> Setup:
    info = client.get_info()
    return Setup(
        camera=camera,
        service=service,
        service_version=info.service_version,
        contract_version=info.contract_version,
        detector_id=info.detector_id,
        model_id=info.model_id,
        model_version=info.model_version,
    )


def measure(
    client: Client, policy: PolicyConfig, setup: Setup, *, captures: int, duration_ms: int
) -> Check:
    """Record ``captures`` captures and keep the times between their frames."""
    turns = [evidence_pb2.HEAD_TURN_LEFT] * policy.liveness.challenge_turns
    asked = evidence_pb2.LivenessChallenge(turns=turns, max_duration_ms=duration_ms)
    recorded = []
    for _ in range(captures):
        trace = client.acquire(STATION, asked).liveness_trace
        offsets = [frame.offset_ms for frame in trace.frames]
        if len(offsets) <= MIN_GAPS:
            raise StoreError(f"a capture has {len(offsets)} frames, too few to measure the pace")
        recorded.append([after - before for before, after in pairwise(offsets)])
    gaps = np.concatenate(recorded)
    low, middle, high = (float(v) for v in np.percentile(gaps, [1, 50, 99]))
    return Check(
        setup=setup,
        policy_version=policy.version,
        captures=captures,
        slowest_fps=min(1000 * len(gaps) / sum(gaps) for gaps in recorded),
        gap_percentiles_ms=(low, middle, high),
        longest_gap_ms=int(gaps.max()),
        gaps=len(gaps),
        gaps_over_limit=int(np.sum(gaps > policy.liveness.max_frame_gap_ms)),
        old_frames=max(map(_old_frames, recorded)),
    )


def _old_frames(gaps: Sequence[int]) -> int:
    usual = float(np.median(gaps))
    return len(list(takewhile(lambda gap: gap < QUEUED_SHARE * usual, gaps)))


def render(checks: Sequence[Check], gate: LivenessPolicy, *, simulated: bool) -> str:
    lines = ["SIMULATED: no camera was measured.", ""] if simulated else []
    for check in checks:
        lines += [*_describe(check, gate), ""]
    return "\n".join(lines).rstrip()


def _describe(check: Check, gate: LivenessPolicy) -> list[str]:
    setup = check.setup
    fast = check.slowest_fps >= REQUIRED_FPS
    low, middle, high = check.gap_percentiles_ms
    over = f"{check.gaps_over_limit} of {check.gaps} over the limit of {gate.max_frame_gap_ms} ms"
    if check.old_frames:
        queue = (
            f"the first {check.old_frames} frames came too fast to be new. Dropping 5 frames does "
            "not empty the queue of this driver: do not record people until that is fixed"
        )
    else:
        queue = (
            "no sign of old frames at the start. This cannot show them if analysing a frame "
            "takes longer than half the interval of the camera"
        )
    return [
        f"{setup.service} {setup.service_version}, {setup.camera}, {setup.detector_id}"
        f" ({check.captures} captures)",
        f"  rate:   {check.slowest_fps:.1f} frames per second in the slowest capture; it "
        f"{'reaches' if fast else 'does NOT reach'} the {REQUIRED_FPS} the simulation asks for",
        f"  gaps:   {low:.0f}, {middle:.0f} and {high:.0f} ms (percentiles 1, 50 and 99), "
        f"longest {check.longest_gap_ms} ms; {over}",
        f"  queue:  {queue}",
    ]
