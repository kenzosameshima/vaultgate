"""Lockout per (station, user) with exponential backoff; the state is immutable."""

from datetime import UTC, datetime, timedelta

from vaultgate.policy.config import LockoutPolicy
from vaultgate.policy.lockout import ANONYMOUS, LockoutKey, Lockouts

POLICY = LockoutPolicy(
    max_failures=3,
    window_s=300,
    base_lockout_s=30,
    backoff_factor=2,
    max_lockout_s=100,
    anonymous_max_failures=5,
    max_unanswered_challenges=2,
)
T0 = datetime(2026, 11, 16, 12, 0, tzinfo=UTC)
MINISTER_AT_DOOR_1 = LockoutKey("door-1", "minister")


def seconds(value: float) -> timedelta:
    return timedelta(seconds=value)


def fail(lockouts: Lockouts, key: LockoutKey, times: int, start: datetime) -> Lockouts:
    for i in range(times):
        lockouts = lockouts.record_failure(key, start + seconds(i), POLICY)
    return lockouts


def test_failures_below_the_limit_do_not_lock() -> None:
    lockouts = fail(Lockouts(), MINISTER_AT_DOOR_1, 2, T0)
    assert lockouts.locked_until(MINISTER_AT_DOOR_1, T0 + seconds(3)) is None


def test_reaching_the_limit_locks_for_the_base_duration() -> None:
    lockouts = fail(Lockouts(), MINISTER_AT_DOOR_1, 3, T0)
    until = lockouts.locked_until(MINISTER_AT_DOOR_1, T0 + seconds(2))
    assert until == T0 + seconds(2) + seconds(30)
    assert lockouts.locked_until(MINISTER_AT_DOOR_1, until) is None


def test_failures_outside_the_window_are_forgotten() -> None:
    lockouts = fail(Lockouts(), MINISTER_AT_DOOR_1, 2, T0)
    lockouts = lockouts.record_failure(MINISTER_AT_DOOR_1, T0 + seconds(301), POLICY)
    assert lockouts.locked_until(MINISTER_AT_DOOR_1, T0 + seconds(301)) is None


def test_each_new_lockout_doubles_up_to_the_cap() -> None:
    lockouts = Lockouts()
    now = T0
    durations = []
    for _ in range(4):
        lockouts = fail(lockouts, MINISTER_AT_DOOR_1, 3, now)
        last_failure = now + seconds(2)
        until = lockouts.locked_until(MINISTER_AT_DOOR_1, last_failure)
        assert until is not None
        durations.append((until - last_failure).total_seconds())
        now = until
    assert durations == [30, 60, 100, 100]


def test_success_resets_failures_and_backoff() -> None:
    lockouts = fail(Lockouts(), MINISTER_AT_DOOR_1, 3, T0)
    lockouts = lockouts.record_success(MINISTER_AT_DOOR_1)
    lockouts = fail(lockouts, MINISTER_AT_DOOR_1, 3, T0 + seconds(60))
    until = lockouts.locked_until(MINISTER_AT_DOOR_1, T0 + seconds(62))
    assert until == T0 + seconds(62) + seconds(30)


def test_a_lockout_is_specific_to_one_station_and_one_user() -> None:
    lockouts = fail(Lockouts(), MINISTER_AT_DOOR_1, 3, T0)
    now = T0 + seconds(3)
    assert lockouts.locked_until(LockoutKey("door-2", "minister"), now) is None
    assert lockouts.locked_until(LockoutKey("door-1", "analyst"), now) is None


def test_anonymous_attempts_use_their_own_limit() -> None:
    key = LockoutKey("door-1", ANONYMOUS)
    lockouts = fail(Lockouts(), key, 4, T0)
    assert lockouts.locked_until(key, T0 + seconds(4)) is None
    lockouts = lockouts.record_failure(key, T0 + seconds(4), POLICY)
    assert lockouts.locked_until(key, T0 + seconds(4)) is not None


def test_recording_returns_a_new_state_and_leaves_the_old_one_untouched() -> None:
    before = Lockouts()
    after = fail(before, MINISTER_AT_DOOR_1, 3, T0)
    assert before.locked_until(MINISTER_AT_DOOR_1, T0 + seconds(2)) is None
    assert after.locked_until(MINISTER_AT_DOOR_1, T0 + seconds(2)) is not None
    assert before == Lockouts()


def test_a_lowered_limit_waits_until_enough_challenges_expire() -> None:
    lockouts = Lockouts()
    for at in (0, 10, 20):
        lockouts = lockouts.record_challenge(MINISTER_AT_DOOR_1, T0 + seconds(at), POLICY)
    resumes = lockouts.issuing_resumes(MINISTER_AT_DOOR_1, T0 + seconds(30), POLICY)
    assert resumes == T0 + seconds(10 + 300)
