"""Stand-ins for a camera session: simulated evidence, a scripted service and a temporary store."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from vaultgate.evaluation.calibration.consent import CAPTURES, PHOTOS, version
from vaultgate.evaluation.calibration.store import Check, Consent, Participant, Setup, Store
from vaultgate.evaluation.liveness import experiments, simulation
from vaultgate.policy.config import PolicyConfig, load_policy
from vaultgate.v1 import evidence_pb2, vision_service_pb2

REPO = Path(__file__).resolve().parents[2]
SHIPPED: PolicyConfig = load_policy(REPO / "config" / "policy.yaml")
START = datetime(2026, 12, 23, 9, 0, tzinfo=UTC)
SETUP = Setup(
    camera="simulated camera",
    service="python",
    service_version="0",
    contract_version="vaultgate.v1",
    detector_id="simulated",
    model_id="simulated",
    model_version="0",
)
TIMING = Check(
    setup=SETUP,
    policy_version=SHIPPED.version,
    captures=1,
    slowest_fps=15,
    gap_percentiles_ms=(60, 67, 80),
    longest_gap_ms=90,
    gaps=100,
    gaps_over_limit=0,
    old_frames=0,
)


def performed(
    scenario: str, asked: evidence_pb2.LivenessChallenge, seed: int = 1, level: float = 0
) -> evidence_pb2.VisionEvidence:
    """What the shipped recorder makes of a simulated scenario."""
    rng = np.random.default_rng(seed)
    return simulation.record(experiments.SCENARIOS[scenario](level, asked, rng), asked)


def store_at(root: Path, *, simulated: bool = True, days: int = 0) -> Store:
    return Store.create(
        root / "calibration", simulated=simulated, clock=lambda: START + timedelta(days=days)
    )


def join(store: Store, *, photos: bool = False, group: str | None = None) -> Participant:
    """A participant who said yes to being captured, and to photos if asked."""
    topics = [CAPTURES, PHOTOS] if photos else [CAPTURES]
    while True:
        person = store.add_participant([Consent(text=version(t, "en"), at=START) for t in topics])
        if group in (None, person.group):
            return person
        store.erase(person.code)


class ScriptedClient:
    """A vision service that answers with whatever ``answer`` makes of the challenge."""

    def __init__(
        self, answer: Callable[[evidence_pb2.LivenessChallenge], evidence_pb2.VisionEvidence]
    ) -> None:
        self._answer = answer
        self.asked: list[evidence_pb2.LivenessChallenge] = []

    def get_info(self) -> vision_service_pb2.GetInfoResponse:
        return vision_service_pb2.GetInfoResponse(
            service_version=SETUP.service_version,
            contract_version=SETUP.contract_version,
            detector_id=SETUP.detector_id,
            model_id=SETUP.model_id,
            model_version=SETUP.model_version,
        )

    def acquire(
        self, station_id: str, challenge: evidence_pb2.LivenessChallenge | None = None
    ) -> evidence_pb2.VisionEvidence:
        assert challenge is not None
        assert station_id == "calibration"
        self.asked.append(challenge)
        return self._answer(challenge)

    def close(self) -> None:
        """Nothing to release."""
