"""What the stored captures say about the shipped limits, and which limits they suggest.

Every verdict is the one of the shipped scorer (``replay``). Limits are proposed from the
genuine captures of one group of participants and judged on the captures of the other, so
nobody is on both sides. The result holds totals only: no trace, no code.
"""

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import ValidationError

from vaultgate.evaluation.calibration.replay import LIMITS, measuring, quantity, replayed_problem
from vaultgate.evaluation.calibration.store import (
    Capture,
    Group,
    Kind,
    Service,
    Setup,
    Store,
    StoreError,
)
from vaultgate.evaluation.liveness.experiments import wilson_interval
from vaultgate.policy.config import LivenessPolicy, PolicyConfig

# The plan of docs/liveness-calibration.md, for the evaluation group. Below it a figure is
# reported as too few to conclude from.
MIN_PARTICIPANTS = 10
MIN_GENUINE = 100
MIN_ATTACKS = 80
# A proposed limit lets this percentage of the genuine captures it came from through.
KEPT_PERCENT = 99
# How far the recorder may be from the furthest frame is about the service, not about people.
NOT_PROPOSED = {"peak_tolerance"}

type Rates = dict[Kind, Rate]
type Condition = tuple[str, str]


@dataclass(frozen=True)
class Rate:
    """Accepted captures and captures of each person, by position, and why others were refused."""

    people: Mapping[int, tuple[int, int]]
    reasons: Mapping[str, int]

    @property
    def accepted(self) -> int:
        return sum(accepted for accepted, _ in self.people.values())

    @property
    def trials(self) -> int:
        return sum(trials for _, trials in self.people.values())

    @property
    def participants(self) -> int:
        return len(self.people)

    @property
    def interval(self) -> tuple[float, float]:
        return wilson_interval(self.accepted, self.trials)

    @property
    def by_person(self) -> tuple[tuple[int, int], ...]:
        """Sorted by rate, so that the order says nothing of who is who."""
        return tuple(sorted(self.people.values(), key=lambda p: (p[0] / p[1], p[1])))

    def conclusive(self, captures: int) -> bool:
        return self.participants >= MIN_PARTICIPANTS and self.trials >= captures


@dataclass(frozen=True)
class Spread:
    """The quantity behind one limit, over the genuine captures."""

    limit: float
    # Percentiles 1, 50 and 99; ``None`` when no capture allows measuring it.
    percentiles: tuple[float, float, float] | None
    beyond: int
    measured: int
    unmeasured: int


@dataclass(frozen=True)
class Analysis:
    simulated: bool
    setup: Setup
    policy_version: str
    gate: LivenessPolicy
    # Of the evaluation group and of the other one.
    participants: Mapping[Group, int]
    discarded: Mapping[str, int]
    shipped: Rates
    conditions: Mapping[Kind, Mapping[Condition, Rate]]
    limits: Mapping[str, Spread]
    # From the genuine captures of the group "limits"; ``None`` if they suggest no valid set.
    proposal: LivenessPolicy | None
    proposed_from: int
    # The captures of the group "evaluation", under the shipped limits and the proposed ones.
    evaluated_shipped: Rates
    evaluated: Rates


def analyse(
    store: Store,
    policy: PolicyConfig,
    *,
    camera: str | None = None,
    service: Service | None = None,
) -> Analysis:
    chosen = [
        capture
        for capture in store.captures()
        if camera in (None, capture.setup.camera) and service in (None, capture.setup.service)
    ]
    kept = [capture for capture in chosen if capture.discarded is None]
    if not kept:
        raise StoreError("no capture to analyse")
    setups = list(dict.fromkeys(capture.setup for capture in kept))
    if len(setups) > 1:
        named = "; ".join(" ".join(s.model_dump().values()) for s in setups)
        raise StoreError(f"captures of different setups are not mixed, choose one: {named}")

    skew = policy.evidence.max_future_skew_s
    gate = measuring(policy.liveness)
    group = {person.code: person.group for person in store.participants()}
    genuine = [c for c in kept if c.kind is Kind.GENUINE]
    measured = {
        name: [None if c.trace is None else quantity(c.trace, name, gate, skew) for c in genuine]
        for name in LIMITS
    }
    source = [group[c.participant] == "limits" for c in genuine]
    proposal = propose(
        {
            name: [v for v, use in zip(values, source, strict=True) if use and v is not None]
            for name, values in measured.items()
        },
        policy.liveness,
    )
    others = [c for c in kept if group[c.participant] == "evaluation"]
    conditions = {
        kind: _by_condition([c for c in kept if c.kind is kind], gate, skew)
        for kind in Kind
        if any(c.kind is kind for c in kept)
    }
    took_part = {c.participant for c in kept}
    return Analysis(
        simulated=store.simulated,
        setup=setups[0],
        policy_version=policy.version,
        gate=policy.liveness,
        participants=Counter(group[code] for code in took_part),
        discarded=Counter(str(c.discarded) for c in chosen if c.discarded is not None),
        shipped=_by_kind(kept, gate, skew),
        conditions=conditions,
        limits={
            name: _spread(values, getattr(gate, name), upper=LIMITS[name].upper)
            for name, values in measured.items()
        },
        proposal=proposal,
        proposed_from=sum(source),
        evaluated_shipped=_by_kind(others, gate, skew),
        evaluated={} if proposal is None else _by_kind(others, measuring(proposal), skew),
    )


# --- rates --------------------------------------------------------------------------------


def _by_kind(captures: Sequence[Capture], gate: LivenessPolicy, skew: float) -> Rates:
    rates = {kind: _rate((c for c in captures if c.kind is kind), gate, skew) for kind in Kind}
    return {kind: rate for kind, rate in rates.items() if rate.trials}


def _by_condition(
    captures: Sequence[Capture], gate: LivenessPolicy, skew: float
) -> dict[Condition, Rate]:
    found = sorted(
        {(name, getattr(c, name)) for c in captures for name in ("distance", "light", "glasses")}
    )
    return {
        (name, value): _rate((c for c in captures if getattr(c, name) == value), gate, skew)
        for name, value in found
    }


def _rate(captures: Iterable[Capture], gate: LivenessPolicy, skew: float) -> Rate:
    verdicts: dict[str, list[str | None]] = {}
    for capture in captures:
        if capture.trace is not None:
            problem = replayed_problem(capture.trace, gate, skew)
            verdicts.setdefault(capture.participant, []).append(problem)
    reasons = Counter(p for problems in verdicts.values() for p in problems if p is not None)
    return Rate(
        {n: (v.count(None), len(v)) for n, v in enumerate(verdicts.values())},
        dict(reasons.most_common()),
    )


# --- limits -------------------------------------------------------------------------------


def _spread(values: Sequence[float | None], limit: float, *, upper: bool) -> Spread:
    found = [value for value in values if value is not None]
    percentiles = None
    if found:
        low, middle, high = (float(v) for v in np.percentile(found, [1, 50, 99]))
        percentiles = (low, middle, high)
    beyond = sum(value > limit if upper else value < limit for value in found)
    return Spread(limit, percentiles, beyond, len(found), len(values) - len(found))


def propose(
    quantities: Mapping[str, Sequence[float]], shipped: LivenessPolicy
) -> LivenessPolicy | None:
    """The strictest limits that let ``KEPT_PERCENT`` of the captures through, one by one.

    Each is rounded to two digits, on the side that lets more through. ``None`` if a limit
    was never measured or if together they are not a valid policy, for instance because the
    turns are not further than the returns. The status and ``NOT_PROPOSED`` never change.
    """
    limits: dict[str, float] = {}
    for name, values in quantities.items():
        if name in NOT_PROPOSED:
            continue
        if not values:
            return None
        limits[name] = _round(_strictest(values, upper=LIMITS[name].upper), up=LIMITS[name].upper)
    try:
        return LivenessPolicy.model_validate(shipped.model_dump() | limits)
    except ValidationError:
        return None


def _strictest(values: Sequence[float], *, upper: bool) -> float:
    """One of the values, not a point between two: it must let that capture through."""
    if upper:
        return float(np.percentile(values, KEPT_PERCENT, method="higher"))
    return float(np.percentile(values, 100 - KEPT_PERCENT, method="lower"))


def _round(value: float, *, up: bool) -> float:
    if value == 0:
        return 0
    digits = 1 - math.floor(math.log10(abs(value)))
    # Clear of binary noise: 0.052 * 1000 is a little over 52.
    scaled = round(value * 10.0**digits, 6)
    return round((math.ceil(scaled) if up else math.floor(scaled)) / 10.0**digits, max(digits, 0))
