"""The analysis as Markdown: totals only, with what they do not allow to conclude."""

from collections.abc import Sequence

from vaultgate.evaluation.calibration.analysis import (
    KEPT_PERCENT,
    MIN_ATTACKS,
    MIN_GENUINE,
    MIN_PARTICIPANTS,
    Analysis,
    Rate,
    Rates,
)
from vaultgate.evaluation.calibration.replay import LIMITS
from vaultgate.evaluation.calibration.store import Kind

# Under this many people, the figures of a condition would be those of a person.
MIN_SHOWN = 3
_RATE_HEADER = [
    "| Captures | Accepted | Rate | 95% interval | People | Accepted per person | Enough? |",
    "| --- | --- | --- | --- | --- | --- | --- |",
]


def render(found: Analysis) -> str:
    setup = found.setup
    lines = [
        f"# Liveness captures{' (SIMULATED)' if found.simulated else ''}",
        "",
        *_warnings(found),
        "",
        f"- **Setup**, as named by the operator: {setup.camera}, {setup.service} service "
        f"{setup.service_version}, {setup.detector_id}, {setup.model_id} {setup.model_version}",
        f"- **Policy**: version {found.policy_version}, liveness status `{found.gate.status}`",
        f"- **People**: {found.participants.get('limits', 0)} whose captures suggest limits, "
        f"{found.participants.get('evaluation', 0)} others on whom they are evaluated",
        f"- **Discarded captures**: {_counts(found.discarded)}",
        "",
        "Captures of one person are not independent, so the intervals are narrower than what is",
        "known about people. Read them with the column per person, which is sorted by rate.",
        "",
        "## Shipped limits, everybody",
        "",
        *_rates(found.shipped),
        "### Why captures were refused",
        "",
        *_reasons(found.shipped),
        "### By condition",
        "",
        *_conditions(found),
        "## What each limit is compared with, over genuine captures",
        "",
        *_limits(found),
        "## Proposed limits",
        "",
        *_proposal(found),
    ]
    text = "\n".join(lines).rstrip() + "\n"
    # However many there are, simulated captures are never enough.
    return text.replace("| yes |", "| simulated |") if found.simulated else text


def _warnings(found: Analysis) -> list[str]:
    lines = []
    if found.simulated:
        lines += ["> **SIMULATED data: no person and no camera was measured.**", ">"]
    lines += [
        "> **Nothing here is calibrated.** These figures and limits are for the owner to judge",
        "> against the criteria fixed before collecting. No file of `config/` was changed.",
    ]
    genuine = found.evaluated_shipped.get(Kind.GENUINE)
    if genuine is None or not genuine.conclusive(MIN_GENUINE):
        lines += [
            ">",
            "> **Do not publish: too few to conclude.** The evaluation group needs at least "
            f"{MIN_PARTICIPANTS}",
            f"> people and {MIN_GENUINE} genuine captures, and with fewer the figures are close to "
            "those of a person.",
        ]
    return lines


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _counts(counted: object) -> str:
    items = dict(counted).items()  # type: ignore[call-overload]
    return ", ".join(f"{name} ({count})" for name, count in items) or "none"


def _row(name: str, rate: Rate, needed: int) -> str:
    low, high = rate.interval
    people = ", ".join(f"{accepted}/{trials}" for accepted, trials in rate.by_person)
    enough = "yes" if rate.conclusive(needed) else "too few to conclude"
    return (
        f"| {name} | {rate.accepted} of {rate.trials} | {_pct(rate.accepted / rate.trials)} "
        f"| {_pct(low)} to {_pct(high)} | {rate.participants} | {people} | {enough} |"
    )


def _needed(kind: Kind) -> int:
    return MIN_GENUINE if kind is Kind.GENUINE else MIN_ATTACKS


def _rates(rates: Rates) -> list[str]:
    return [*_RATE_HEADER, *(_row(kind, rate, _needed(kind)) for kind, rate in rates.items()), ""]


def _reasons(rates: Rates) -> list[str]:
    return [*(f"- {kind}: {_counts(rate.reasons)}" for kind, rate in rates.items()), ""]


def _conditions(found: Analysis) -> list[str]:
    lines = []
    for kind, rows in found.conditions.items():
        lines += [f"#### {kind}", "", *_RATE_HEADER]
        for (name, value), rate in rows.items():
            if rate.participants < MIN_SHOWN:
                lines.append(f"| {name}: {value} | fewer than {MIN_SHOWN} people | | | | | |")
            else:
                lines.append(_row(f"{name}: {value}", rate, _needed(kind)))
        lines.append("")
    return lines


def _limits(found: Analysis) -> list[str]:
    lines = [
        "Each value is the strictest limit that the capture would still meet, whatever happens to",
        "the other limits. A capture where it cannot be measured, for instance because the turns",
        "were not seen, is counted in the last column. A `max_` limit suits people when it is",
        "above percentile 99, and a `min_` limit when it is below percentile 1. The table includes",
        "everybody, so limits chosen from it would leave nobody to evaluate them on.",
        "",
        "| Limit | Shipped | Percentile 1 | 50 | 99 | Beyond the limit | Not measured |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, spread in found.limits.items():
        shown: Sequence[str] = ("", "", "")
        if spread.percentiles is not None:
            shown = [f"{value:.3g}" for value in spread.percentiles]
        if LIMITS[name].whole and spread.percentiles is not None:
            shown = [f"{value:.0f}" for value in spread.percentiles]
        lines.append(
            f"| `{name}` | {spread.limit:g} | {' | '.join(shown)} "
            f"| {spread.beyond} of {spread.measured} | {spread.unmeasured} |"
        )
    return [*lines, ""]


def _proposal(found: Analysis) -> list[str]:
    if found.proposal is None:
        return [
            f"None. The {found.proposed_from} genuine captures of the first group do not suggest a "
            "valid set of limits:",
            "one was never measured, or the turns were not clearly further than the returns.",
        ]
    lines = [
        f"From {found.proposed_from} genuine captures of the first group only. Each limit is the "
        "strictest that",
        f"lets {KEPT_PERCENT}% of them through, rounded to let more through. Together they refuse "
        "more than each alone.",
        "",
        "| Limit | Shipped | Proposed |",
        "| --- | --- | --- |",
    ]
    lines += [
        f"| `{name}` | {getattr(found.gate, name):g} | {getattr(found.proposal, name):g} |"
        for name in LIMITS
    ]
    return [
        *lines,
        "",
        "### On the other people, with the shipped limits",
        "",
        *_rates(found.evaluated_shipped),
        "### On the other people, with the proposed limits",
        "",
        *_rates(found.evaluated),
        *_reasons(found.evaluated),
    ]
