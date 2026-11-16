"""Enrolled identities as the policy sees them: decrypted templates in memory.

Templates are keyed by technique, ``(model_id, detector_id)``, because
embeddings of different models (or of the same model behind a different
detector and alignment) are not comparable.

The ``Gallery`` protocol signals absence with ``None``, never with an
exception: a mapping's ``KeyError`` would make a storage failure look like
"no such user", turning an internal error into an ordinary failed attempt.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from vaultgate.identifiers import USER_ID_RE
from vaultgate.pipeline.types import Embedding
from vaultgate.policy.config import Level

type TechniqueKey = tuple[str, str]


@dataclass(frozen=True)
class EnrolledUser:
    user_id: str
    clearance: Level
    templates: Mapping[TechniqueKey, tuple[Embedding, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if USER_ID_RE.fullmatch(self.user_id) is None:
            raise ValueError(f"invalid user id {self.user_id!r}")
        object.__setattr__(self, "clearance", Level(self.clearance))

    def templates_for(self, technique: TechniqueKey) -> tuple[Embedding, ...]:
        return self.templates.get(technique, ())


class Gallery(Protocol):
    def find(self, user_id: str) -> EnrolledUser | None:
        """The enrolled user, or ``None`` if there is none; failures raise."""
        ...

    def users(self) -> Iterable[EnrolledUser]: ...


class InMemoryGallery:
    """A ``Gallery`` over users already loaded into memory."""

    def __init__(self, users: Iterable[EnrolledUser]) -> None:
        self._users = {user.user_id: user for user in users}

    def find(self, user_id: str) -> EnrolledUser | None:
        return self._users.get(user_id)

    def users(self) -> Iterable[EnrolledUser]:
        return tuple(self._users.values())
