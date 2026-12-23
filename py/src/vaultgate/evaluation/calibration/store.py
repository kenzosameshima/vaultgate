"""Where a calibration session keeps its captures, and how it forgets them.

One JSON file per participant and per capture, under ``data/``. The models below are all
that can be written: no field takes an image, a video, an embedding or a name, and unknown
fields are refused. A capture is stored only for people whose consent to the current text
is on file.
"""

import json
import secrets
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator

from vaultgate.errors import VaultGateError
from vaultgate.evaluation.calibration.consent import CAPTURES, PHOTOS, RETENTION_DAYS, topic_of

# No vowels: a code never spells a word, and never looks like a field of the files.
CODE_ALPHABET = "bcdfghjkmnpqrstvwxz23456789"
CODE_LENGTH = 8
# People are shared out evenly within every block of this many arrivals.
BLOCK = 4


class StoreError(VaultGateError):
    """The calibration store cannot do what was asked."""


class ConsentMissingError(StoreError):
    """Someone in the capture has not agreed to it."""


class Kind(StrEnum):
    """What a capture shows. Every kind but the first is an attack."""

    GENUINE = "genuine"
    FLAT_PRINT = "flat-print"
    BENT_PRINT = "bent-print"
    HARD_CUT = "hard-cut"
    ANGLE_PHOTOS = "angle-photos"
    SCRUBBED_VIDEO = "scrubbed-video"
    MATCHING_VIDEO = "matching-video"
    PERSON_AFTER_PHOTO = "person-after-photo"


type Distance = Literal["near", "normal", "far"]
type Light = Literal["even", "dim", "backlit"]
type Glasses = Literal["none", "clear", "tinted"]
type Group = Literal["limits", "evaluation"]
type Service = Literal["cpp", "python"]
type DiscardReason = Literal["interrupted", "mislabelled"]
type Code = str


class _Stored(BaseModel):
    # Measurements are not finite when a detector fails, and errors must not quote them.
    model_config = ConfigDict(
        extra="forbid", frozen=True, hide_input_in_errors=True, ser_json_inf_nan="constants"
    )


class _File(_Stored):
    schema_version: Literal[1] = 1


class Origin(_File):
    # Set when the store is created; every report repeats it.
    simulated: bool


class Consent(_Stored):
    # ``consent.version`` of the text the person read.
    text: str = Field(pattern=r"^[a-z]+-[0-9]+-[a-z]{2}$")
    at: AwareDatetime


class Participant(_File):
    code: Code = Field(pattern=r"^[a-z0-9]{8}$")
    # Limits are proposed from one group and evaluated on the other.
    group: Group
    consents: list[Consent]


class Setup(_Stored):
    """What recorded a capture. The camera and the service are as the operator named them."""

    camera: str = Field(min_length=1, max_length=80)
    service: Service
    service_version: str
    contract_version: str
    detector_id: str
    model_id: str
    model_version: str


class Check(_File):
    """The pace of a camera and a service, measured without anybody."""

    setup: Setup
    policy_version: str
    captures: int
    slowest_fps: float
    # Percentiles 1, 50 and 99.
    gap_percentiles_ms: tuple[float, float, float]
    longest_gap_ms: int
    gaps: int
    gaps_over_limit: int
    # Most frames at the start of a capture that came too fast to be new.
    old_frames: int


class StoredFrame(_Stored):
    offset_ms: int
    face_count: int
    box: tuple[float, float, float, float] | None
    # Right eye, left eye, nose, right and left mouth corner; ``None`` if any was missing.
    landmarks: (
        tuple[
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
        ]
        | None
    )
    # Whether the service sent an embedding, and its cosine similarity to that of the last
    # frame; ``None`` when they could not be compared.
    key_frame: bool
    similarity: float | None


class Trace(_Stored):
    turns: list[Literal["left", "right"]]
    max_duration_ms: int
    # Microseconds from the issuing of the challenge; ``None`` when the service sent no
    # valid time. No date is kept.
    started_us: int | None
    captured_us: int | None
    # Whether the embedding of the last frame was the one of the evidence.
    ends_in_matched: bool
    frames: list[StoredFrame]


class Quality(_Stored):
    """Of the last frame, as the service reports it."""

    sharpness: float
    brightness: float
    contrast: float
    face_size_px: float
    yaw_deg: float = 0
    pitch_deg: float = 0
    roll_deg: float = 0


class Label(_Stored):
    """What the operator says a capture shows."""

    kind: Kind
    # Who performs a genuine capture; whom the photo or video of an attack shows.
    participant: Code
    # Who turns their own head after showing the photo; only for that attack.
    performer: Code | None = None
    distance: Distance
    light: Light
    glasses: Glasses


class Capture(_File, Label):
    setup: Setup
    policy_version: str
    trace: Trace | None
    quality: Quality | None
    discarded: DiscardReason | None = None

    @model_validator(mode="after")
    def _check_content(self) -> Self:
        if (self.trace is None) != (self.discarded is not None):
            raise ValueError("a capture has a trace unless it was discarded")
        return self


class Store:
    """A directory of captures. Everything in it is simulated, or nothing is."""

    def __init__(self, root: Path, origin: Origin, clock: Callable[[], datetime]) -> None:
        self.root = root
        self.simulated = origin.simulated
        self._clock = clock

    @classmethod
    def create(
        cls, root: Path, *, simulated: bool, clock: Callable[[], datetime] | None = None
    ) -> Self:
        """Open the store at ``root``, creating it when there is none."""
        _require_ignored(root)
        path = root / "store.json"
        if not path.exists():
            _write(path, Origin(simulated=simulated))
        store = cls.open(root, clock=clock)
        if store.simulated != simulated:
            was, now = ("simulated", "real") if store.simulated else ("real", "simulated")
            raise StoreError(f"{root} holds {was} captures; keep {now} ones in another store")
        return store

    @classmethod
    def open(cls, root: Path, *, clock: Callable[[], datetime] | None = None) -> Self:
        if not (root / "store.json").is_file():
            raise StoreError(f"no calibration store at {root}; start with the camera check")
        return cls(root, _read(root / "store.json", Origin), clock or _now)

    @property
    def report_path(self) -> Path:
        return self.root / "report.md"

    # --- people ---------------------------------------------------------------------------

    def add_participant(self, consents: Sequence[Consent]) -> Participant:
        """File someone who agreed, under a new random code and in a random group."""
        people = self.participants()
        taken = {person.code for person in people}
        while (code := _random_code()) in taken:
            pass
        person = Participant(
            code=code, group=_draw_group([p.group for p in people]), consents=list(consents)
        )
        _require_consent(person, CAPTURES)
        _write(self._participant_path(code), person)
        return person

    def add_consent(self, code: Code, consent: Consent) -> None:
        person = self.participant(code)
        consents = [*person.consents, consent]
        _write(self._participant_path(code), person.model_copy(update={"consents": consents}))

    def participant(self, code: Code) -> Participant:
        path = self._participant_path(code)
        if not path.is_file():
            raise ConsentMissingError(f"no participant {code}: nobody agreed under this code")
        return _read(path, Participant)

    def participants(self) -> list[Participant]:
        return [_read(p, Participant) for p in sorted((self.root / "participants").glob("*.json"))]

    def expired(self) -> list[Code]:
        """Participants whose captures may no longer be kept."""
        oldest = self._clock() - timedelta(days=RETENTION_DAYS)
        return [
            person.code
            for person in self.participants()
            if any(consent.at < oldest for consent in person.consents)
        ]

    def erase(self, code: Code) -> int:
        """Delete everything about ``code``; return the number of captures deleted.

        Files are found by their bytes, so damaged ones and those left by a crash go too.
        The participant goes last, so that an interrupted erasure can be repeated.
        """
        person = self._participant_path(code)
        if not person.is_file():
            raise StoreError(f"no participant {code}")
        # Its figures were computed with these captures.
        self.report_path.unlink(missing_ok=True)
        erased = 0
        mark = json.dumps(code).encode()
        for path in sorted(p for p in self.root.rglob("*") if p.is_file() and p != person):
            if mark in path.read_bytes():
                path.unlink()
                erased += path.suffix == ".json"
        person.unlink()
        return erased

    # --- captures -------------------------------------------------------------------------

    def require_consent(self, label: Label) -> None:
        """Refuse a capture unless everybody in it agreed and its labels make sense."""
        self._require_current()
        shown = self.participant(label.participant)
        _require_consent(shown, CAPTURES)
        if label.kind is not Kind.GENUINE:
            _require_consent(shown, PHOTOS)
        if (label.performer is not None) != (label.kind is Kind.PERSON_AFTER_PHOTO):
            raise StoreError(f"name who turns their head for {Kind.PERSON_AFTER_PHOTO}, only")
        if label.performer is None:
            return
        performer = self.participant(label.performer)
        _require_consent(performer, CAPTURES)
        if performer.code == shown.code:
            raise StoreError("the person who turns must not be the one in the photo")
        if performer.group != shown.group:
            raise StoreError(
                f"the person who turns is in the other group: choose one from {shown.group!r}"
            )

    def add_capture(self, capture: Capture) -> int:
        self.require_consent(capture)
        number = max((int(p.stem) for p in self._capture_paths()), default=0) + 1
        _write(self._capture_path(number), capture)
        return number

    def discard(self, number: int, reason: DiscardReason) -> None:
        """Drop what was measured; keep that a capture was discarded, and why."""
        path = self._capture_path(number)
        if not path.is_file():
            raise StoreError(f"no capture {number}")
        kept = {"trace": None, "quality": None, "discarded": reason}
        _write(path, _read(path, Capture).model_copy(update=kept))

    def captures(self) -> list[Capture]:
        self._require_current()
        return [_read(path, Capture) for path in self._capture_paths()]

    # --- the camera check -----------------------------------------------------------------

    def save_check(self, check: Check) -> None:
        _write(self._check_path(check.setup.service), check)

    def checks(self) -> list[Check]:
        return [_read(path, Check) for path in sorted(self.root.glob("check-*.json"))]

    # --- files ----------------------------------------------------------------------------

    def _require_current(self) -> None:
        if self.expired():
            raise StoreError(
                f"some captures are older than the {RETENTION_DAYS} days people were told; "
                "run `erase --expired` first"
            )

    def _check_path(self, service: str) -> Path:
        return self.root / f"check-{service}.json"

    def _capture_path(self, number: int) -> Path:
        return self.root / "captures" / f"{number}.json"

    def _capture_paths(self) -> list[Path]:
        return sorted((self.root / "captures").glob("*.json"), key=lambda p: int(p.stem))

    def _participant_path(self, code: Code) -> Path:
        if len(code) != CODE_LENGTH or not (code.isascii() and code.isalnum()):
            raise StoreError("a participant code is 8 letters and digits")
        return self.root / "participants" / f"{code}.json"


def _now() -> datetime:
    return datetime.now(UTC)


def _random_code() -> Code:
    return "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))


def _draw_group(assigned: Sequence[Group]) -> Group:
    """At random, among the places left in the current block."""
    each = (len(assigned) // BLOCK + 1) * BLOCK // 2
    groups: tuple[Group, Group] = ("limits", "evaluation")
    places = [group for group in groups for _ in range(each - assigned.count(group))]
    return secrets.choice(places)


def _require_consent(person: Participant, topic: str) -> None:
    if any(topic_of(consent.text) == topic for consent in person.consents):
        return
    if any(consent.text.startswith(f"{topic}-") for consent in person.consents):
        raise ConsentMissingError(f"{person.code} agreed to another version of the text: ask again")
    raise ConsentMissingError(f"{person.code} did not agree to the text about {topic}")


def _require_ignored(root: Path) -> None:
    """Inside a repository, only ``data/`` is ignored by git."""
    path = root.resolve()
    repository = next((p for p in (path, *path.parents) if (p / ".git").exists()), None)
    if repository is not None and repository / "data" not in path.parents:
        raise StoreError(f"{root} could be committed by mistake: use a directory under data/")


def _read[M: BaseModel](path: Path, model: type[M]) -> M:
    try:
        return model.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        raise StoreError(f"{path}: {exc}") from exc


def _write(path: Path, content: BaseModel) -> None:
    """Replace ``path`` in one step, so that a crash leaves the old file or the new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(content.model_dump_json(), encoding="utf-8", newline="\n")
    temporary.replace(path)
