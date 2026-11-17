"""The policy's output: a decision with everything the audit log must record."""

from dataclasses import asdict, dataclass
from datetime import datetime
from enum import IntEnum

from google.protobuf.timestamp_pb2 import Timestamp

from vaultgate.pipeline.classification import Metric
from vaultgate.policy.config import Level
from vaultgate.v1 import auth_pb2


class Reason(IntEnum):
    """Why access was granted or denied; values match ``vaultgate.v1.DecisionReason``."""

    GRANTED = 1
    NO_FACE = 2
    MULTIPLE_FACES = 3
    LOW_QUALITY = 4
    LIVENESS_FAILED = 5
    NO_MATCH = 6
    LEVEL_DENIED = 7
    LOCKED_OUT = 8
    CLAIM_REQUIRED = 9
    STALE_EVIDENCE = 10
    VISION_UNAVAILABLE = 11
    INTERNAL_ERROR = 12
    UNSUPPORTED_MODEL = 13


@dataclass(frozen=True)
class Decision:
    granted: bool
    reason: Reason
    request_id: str
    station_id: str
    requested_level: int
    claimed_user_id: str | None
    matched_user_id: str
    # Clearance of the matched identity; None when nothing matched.
    effective_level: Level | None
    score: float | None
    threshold: float | None
    metric: Metric | None
    decided_at: datetime
    policy_version: str
    config_digest: str
    model_id: str
    model_version: str
    detector_id: str
    # Free-text explanation for the audit log only; never shown at the door.
    detail: str

    def __post_init__(self) -> None:
        if self.granted is not (self.reason is Reason.GRANTED):
            raise ValueError("granted must be true exactly when the reason is GRANTED")

    def to_record(self) -> dict[str, object]:
        """The audit record of this decision: JSON values only, the reason by name."""
        record = asdict(self)
        record.update(reason=self.reason.name, decided_at=self.decided_at.isoformat())
        return record

    def to_proto(self, audit_id: str = "") -> auth_pb2.AuthDecision:
        decided_at = Timestamp()
        decided_at.FromDatetime(self.decided_at)
        return auth_pb2.AuthDecision(
            granted=self.granted,
            reason=auth_pb2.DecisionReason.ValueType(self.reason),
            matched_user_id=self.matched_user_id,
            effective_level=auth_pb2.AccessLevel.ValueType(self.effective_level or 0),
            score=self.score if self.score is not None else 0.0,
            threshold=self.threshold if self.threshold is not None else 0.0,
            audit_id=audit_id,
            decided_at=decided_at,
            policy_version=self.policy_version,
            request_id=self.request_id,
        )
