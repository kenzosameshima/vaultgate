"""Exceptions shared across VaultGate.

Every one of them ends in a denied access decision. Their type only tells the
policy and the audit log *why* access was denied.
"""


class VaultGateError(Exception):
    """Base class for VaultGate errors."""


class ConfigError(VaultGateError):
    """A configuration file is missing, malformed or incoherent."""


class EvidenceUnavailableError(VaultGateError):
    """The vision side cannot produce evidence right now (camera, file or model)."""


class AcquisitionError(EvidenceUnavailableError):
    """The camera or image source could not deliver a frame."""


class ModelUnavailableError(EvidenceUnavailableError):
    """A model file is missing, unreadable or fails its integrity check."""


class LandmarksUnavailableError(EvidenceUnavailableError):
    """The configured detector reports no landmarks, which a liveness challenge needs."""


class CaptureStoppedError(VaultGateError):
    """The caller cancelled the capture or its deadline passed; there is no evidence."""


class ScoreMismatchError(VaultGateError):
    """Scores, thresholds or embeddings of different metrics or models were compared."""


class CalibrationError(VaultGateError):
    """A threshold cannot be derived honestly from the available scores."""


class UnansweredChallengesError(VaultGateError):
    """Too many liveness challenges went unanswered; no other is issued for now."""


class VaultError(VaultGateError):
    """The template key is missing or malformed, or a stored template fails authentication."""
