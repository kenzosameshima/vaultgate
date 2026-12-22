"""Lockout after repeated failures, keyed by (station, user), with exponential backoff.

The same key limits the liveness challenges that go unanswered: each is recorded when it is
issued and forgotten when its attempt is decided, and too many inside the window end the
issuing of others until the oldest leaves it. There is no backoff: whoever stays just under
a limit never meets one, so it would only prolong the harm to the person at the door.

Keying by station and claimed user, instead of by user alone, limits the
denial of service an attacker can inflict: failing on purpose with someone
else's identity locks that person out at *that* station only. Unclaimed 1:N
attempts share an anonymous key per station with their own, higher limit.

The state is an immutable value: every operation returns a new ``Lockouts``,
so the policy engine stays a pure function of its inputs.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from types import MappingProxyType

from vaultgate.policy.config import LockoutPolicy

# User id of unclaimed 1:N attempts; not a valid user id.
ANONYMOUS = "*"


@dataclass(frozen=True)
class LockoutKey:
    station_id: str
    user_id: str


@dataclass(frozen=True)
class LockoutEntry:
    # Failure times still inside the counting window.
    failures: tuple[datetime, ...] = ()
    # Lockouts served since the last success; drives the backoff.
    strikes: int = 0
    locked_until: datetime | None = None
    # Issue times of the liveness challenges with no decision on an answer to them.
    unanswered: tuple[datetime, ...] = ()


def _empty() -> Mapping[LockoutKey, LockoutEntry]:
    return MappingProxyType({})


@dataclass(frozen=True)
class Lockouts:
    entries: Mapping[LockoutKey, LockoutEntry] = field(default_factory=_empty)

    def _with(self, key: LockoutKey, entry: LockoutEntry | None) -> "Lockouts":
        updated = dict(self.entries)
        if entry is None:
            updated.pop(key, None)
        else:
            updated[key] = entry
        return Lockouts(MappingProxyType(updated))

    def locked_until(self, key: LockoutKey, now: datetime) -> datetime | None:
        """End of the active lockout for ``key``, or ``None`` if it may try now."""
        entry = self.entries.get(key)
        if entry is None or entry.locked_until is None or now >= entry.locked_until:
            return None
        return entry.locked_until

    def record_failure(self, key: LockoutKey, now: datetime, policy: LockoutPolicy) -> "Lockouts":
        entry = self.entries.get(key, LockoutEntry())
        if entry.locked_until is not None and now < entry.locked_until:
            return self  # attempts during a lockout neither count nor extend it
        window = timedelta(seconds=policy.window_s)
        failures = (*(t for t in entry.failures if now - t < window), now)
        limit = policy.anonymous_max_failures if key.user_id == ANONYMOUS else policy.max_failures
        if len(failures) < limit:
            return self._with(key, replace(entry, failures=failures, locked_until=None))
        duration = min(
            policy.base_lockout_s * policy.backoff_factor**entry.strikes, policy.max_lockout_s
        )
        return self._with(
            key,
            replace(
                entry,
                failures=(),
                strikes=entry.strikes + 1,
                locked_until=now + timedelta(seconds=duration),
            ),
        )

    def issuing_resumes(
        self, key: LockoutKey, now: datetime, policy: LockoutPolicy
    ) -> datetime | None:
        """When ``key`` may be issued a challenge again, or ``None`` if it may be now."""
        pending = self._unanswered(key, now, policy)
        excess = len(pending) - policy.max_unanswered_challenges
        return None if excess < 0 else pending[excess] + timedelta(seconds=policy.window_s)

    def record_challenge(self, key: LockoutKey, now: datetime, policy: LockoutPolicy) -> "Lockouts":
        """A challenge was issued to ``key``; it counts as unanswered from now on."""
        entry = self.entries.get(key, LockoutEntry())
        return self._with(
            key, replace(entry, unanswered=(*self._unanswered(key, now, policy), now))
        )

    def answer_challenge(self, key: LockoutKey, issued_at: datetime) -> "Lockouts":
        """The attempt with the challenge issued at ``issued_at`` was decided."""
        entry = self.entries.get(key)
        if entry is None or issued_at not in entry.unanswered:
            return self
        pending = list(entry.unanswered)
        pending.remove(issued_at)
        entry = replace(entry, unanswered=tuple(pending))
        return self._with(key, None if entry == LockoutEntry() else entry)

    def _unanswered(
        self, key: LockoutKey, now: datetime, policy: LockoutPolicy
    ) -> tuple[datetime, ...]:
        """Issue times inside the window, oldest first."""
        window = timedelta(seconds=policy.window_s)
        entry = self.entries.get(key, LockoutEntry())
        return tuple(sorted(t for t in entry.unanswered if now - t < window))

    def record_success(self, key: LockoutKey) -> "Lockouts":
        return self._with(key, None) if key in self.entries else self
