"""Renders the liveness simulation as docs/liveness-evaluation.md, as a chart and as JSON.

The prose states no result: every measured number in the page is taken from the results.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from xml.sax.saxutils import escape

from vaultgate.evaluation.liveness.experiments import (
    ATTACK_SWEEPS,
    COST_FPS,
    LOOSE_FACTOR,
    NOMINAL,
    TIGHT_SHARE,
    TURNS,
    VIDEO_STEP_DEG,
    Outcome,
    Results,
    Sweep,
    wilson_interval,
)
from vaultgate.evaluation.liveness.simulation import MAX_VIEW_DEG, START_SD_DEG

WARNING = [
    "> **These are simulated geometry results, not measurements.** No person, camera, print,",
    "> screen or mask was involved: a simple 3D head is projected onto an ideal camera, and",
    "> every spread is an assumption. They cannot justify changing the `status` of the",
    "> liveness check to `calibrated`, or any limit in `config/policy.yaml`: only consented",
    "> captures and physical attacks can (ADR 0013).",
    ">",
    "> **Embedding similarity on turned faces is not simulated.** In this page a face always",
    "> matches itself and never matches another one, whatever the pose. Nothing here says",
    "> whether real embeddings of a turned face stay above `min_key_frame_similarity`.",
]


def to_json(results: Results) -> dict[str, object]:
    return asdict(results)


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _level(name: str, value: float) -> str:
    return f"{100 * value:g}" if name in ("noise", "still") else f"{value:g}"


def _rate(outcome: Outcome) -> str:
    low, high = wilson_interval(outcome.accepted, outcome.trials)
    return (
        f"{outcome.accepted} of {outcome.trials} | {_pct(outcome.rate)} "
        f"| {_pct(low)} to {_pct(high)}"
    )


def _main_reason(outcome: Outcome) -> str:
    if not outcome.reasons:
        return "none refused"
    reason, count = next(iter(outcome.reasons.items()))
    return f"{reason} ({count})"


def render_markdown(results: Results, meta: Mapping[str, str], command: str, chart: str) -> str:
    lines = [
        "# Liveness evaluation (simulated)",
        "",
        *WARNING,
        "",
        "Generated; do not edit by hand. The method and its assumptions are at the end. To",
        "reproduce the page:",
        "",
        "```sh",
        command,
        "```",
        "",
        *(f"- **{key}**: {value}" for key, value in meta.items()),
        f"- **Trials**: {results.trials} per condition, seed {results.seed}. Intervals are 95%",
        "  Wilson score intervals: they cover the sampling of the simulation, not its realism.",
        "",
        f"![Acceptance against turn angle, landmark noise, frame rate and bend]({chart})",
        "",
        "The levels in the chart are evenly spaced, not to scale. The bands are the intervals.",
        "",
        "## Genuine performances",
        "",
        "One value varies per table; the others stay at the nominal style (see Method). A",
        "refusal here is a person turned away.",
        "",
    ]
    for sweep in results.genuine:
        lines += _sweep_table(sweep)
    lines += _costs(results)
    lines += _attacks(results)
    lines += _guesses(results)
    lines += _limits(results)
    lines += _weaknesses(results)
    lines += _method()
    return "\n".join(lines) + "\n"


def _sweep_table(sweep: Sweep) -> list[str]:
    return [
        f"### {sweep.title}",
        "",
        f"| {sweep.axis.capitalize()} | Accepted | Rate | 95% interval | Most frequent refusal |",
        "| --- | --- | --- | --- | --- |",
        *(
            f"| {_level(sweep.name, o.level)} | {_rate(o)} | {_main_reason(o)} |"
            for o in sweep.outcomes
        ),
        "",
    ]


def _costs(results: Results) -> list[str]:
    """One row per speed and one column per frame rate."""
    rows: dict[float, list[str]] = {}
    for cost in results.costs:
        cell = f"{_pct(cost.accepted / cost.trials)} ({_pct(cost.accepted_without / cost.trials)})"
        rows.setdefault(cost.speed_deg_s, []).append(cell)
    share = results.limits["max_step_share"].limit
    return [
        "### What asking for a gradual turn costs",
        "",
        f"No step between two frames may exceed {share:g} of its turn (`max_step_share`), or a",
        "hard cut between photos would pass. A head that turns too fast for the frame rate",
        "looks the same as a cut. Each cell is the rate accepted and, in brackets, the rate for",
        "the same captures without this limit; the difference is what it costs. Frames are",
        "evenly spaced here, and 4 per second is the slowest rate `max_frame_gap_ms` allows.",
        "",
        "| Mean degrees per second | " + " | ".join(f"{fps:g} fps" for fps in COST_FPS) + " |",
        "| --- " * (len(COST_FPS) + 1) + "|",
        *(f"| {speed:g} | " + " | ".join(cells) + " |" for speed, cells in rows.items()),
        "",
    ]


def _attacks(results: Results) -> list[str]:
    lines = [
        "## Attacks",
        "",
        "The attacker sees the challenge: pictures that move do so in the directions asked, at",
        "the pace of a head. Acceptance here means the liveness check would not",
        "stop the attack. The largest shift is the 99th percentile over the trials of the",
        "largest change of parallax in the capture; a turn needs `min_turn_shift`.",
        "",
        "| Attack | How | Accepted | Rate | 95% interval | Largest shift | Most frequent refusal |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for attack in results.attacks:
        o = attack.outcome
        shift = "not measured" if o.shift_p99 is None else f"{o.shift_p99:.3f}"
        lines.append(
            f"| {attack.name} | {attack.description} | {_rate(o)} | {shift} | {_main_reason(o)} |"
        )
    lines.append("")
    for sweep in results.attack_sweeps:
        lines += _sweep_table(sweep)
    return lines


def _guesses(results: Results) -> list[str]:
    lines = [
        "## Guessing the challenge",
        "",
        "Chance that a video of a random sequence of the right length shows the sequence",
        "asked. The second column is one try; the third is at least one success in the",
        f"{results.max_failures} tries before the lockout starts (`max_failures`). The",
        "simulated rate also counts the refusals of a video that does match.",
        "",
        "| Turns | One try | Before a lockout | Simulated, accepted | Rate | 95% interval |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    lines += [
        f"| {g.turns} | {_pct(g.exact)} | {_pct(g.before_lockout)} | {_rate(g.simulated)} |"
        for g in results.guesses
    ]
    return [
        *lines,
        "",
        "This only bounds an attacker with one video of a whole sequence. One with a video of",
        "every sequence, or who moves through a video by hand, reads the challenge and does not",
        "guess.",
        "",
    ]


def _limits(results: Results) -> list[str]:
    trials = next(iter(results.limits.values())).trials
    lines = [
        "## The current limits",
        "",
        f"What {trials} nominal performances measure, at the worst moment of each capture,",
        "against the limit in `config/policy.yaml`. The rule was fixed before the run: a limit",
        f"*looks tight* when more than {_pct(TIGHT_SHARE)} of the performances break it, and",
        f"*looks loose* when 99% of them stay clear of it by a factor of {LOOSE_FACTOR}. This",
        "says where a real calibration should look first. It is not a proposal to change them.",
        "",
        "| Limit | Value | 1st percentile | Median | 99th percentile | Beyond the limit "
        "| Assessment |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, check in results.limits.items():
        low, middle, high = (f"{v:.3g}" if v < 1000 else f"{v:.0f}" for v in check.percentiles)  # noqa: PLR2004
        lines.append(
            f"| `{name}` | {check.limit:g} | {low} | {middle} | {high} "
            f"| {check.beyond} of {check.trials} | {check.assessment} |"
        )
    return [
        *lines,
        "",
        "- The assessment depends on the nominal style. The tables above show what happens",
        "  away from it: limits that look loose here refuse slow cameras or distant subjects.",
        "- `max_return_shift` and `max_frontal_parallax` are compared with single frames, so",
        "  they act on the landmark noise as much as on the pose. The first frame counts twice:",
        "  every shift in the capture is measured from it.",
        "- `max_duration_ms` is also where the recorder stops, so no capture can exceed it. A",
        "  performance that needs longer is cut and then refused for its turns or for not ending",
        "  frontal. The recorder also waits until then when the head never settles close enough",
        "  to its first frame.",
        "- `max_step_share` ties the speed of a turn to the frame rate: see its cost above.",
        "- `peak_tolerance` is not judged: the recorder embeds the furthest frame itself, so an",
        "  honest service never uses the tolerance.",
        "- `min_key_frame_similarity` is not judged: embeddings are not simulated.",
        "",
    ]


def _weaknesses(results: Results) -> list[str]:
    rate = {attack.name: _pct(attack.outcome.rate) for attack in results.attacks}
    sweeps = {sweep.name: sweep for sweep in results.attack_sweeps}
    bend = max(sweeps["bend"].outcomes, key=lambda o: o.rate)
    close = max(sweeps["close"].outcomes, key=lambda o: o.rate)
    nominal = next(iter(results.limits.values())).trials
    coarse = [o for o in sweeps["scrub"].outcomes if VIDEO_STEP_DEG < o.level < NOMINAL.angle_deg]
    halfway = max(coarse, key=lambda o: o.level)
    still = max(sweeps["still"].outcomes, key=lambda o: o.rate)
    return [
        "## What the design cannot stop",
        "",
        f"- **A matching video** ({rate['video, same challenge']} accepted here). On a flat",
        "  screen it has the parallax of the head it shows.",
        f"- **A video scrubbed by hand** ({rate['scrubbed video']} accepted here): the victim",
        "  turning to each side, moved back and forth in the order asked. It needs neither a",
        "  guess nor a recording of the right sequence, so the random challenge gives no",
        "  protection against it.",
        f"- **A few more photos.** A hard cut between three photos is refused ({rate['hard cut']}",
        "  accepted here, when noise makes a step look smaller than the turn). Photos",
        f"  {halfway.level:g} degrees apart, one more on each side, reach {_pct(halfway.rate)}.",
        "  The limit on the steps raises the effort of the attacker, no more.",
        "- **A 3D mask or a bust.** It has the geometry of a head, so to this simulation it is a",
        "  genuine performance; only the embeddings could tell, and they are made to match.",
        f"- **A compromised vision service** ({rate['fabricated trace']} accepted here). It can",
        "  write any trace, and the core cannot tell.",
        f"- **A bent print**, in part: at best {_pct(bend.rate)} accepted here, at an arc of",
        f"  {bend.level:g} degrees. A picture folded or moulded into relief moves towards a mask.",
        f"- **A flat print close to the camera**, rarely: at best {_pct(close.rate)} accepted",
        f"  here, at {close.level:g} mm. The parallax of a flat picture only stays constant from",
        "  afar; up close, perspective moves it when the picture is turned. An enlarged print",
        "  does the same from further away.",
        "- **An interactive deepfake** on a screen or a virtual camera follows any challenge. It",
        "  was not simulated.",
        "",
        "Two more points for the calibration:",
        "",
        "- **A swapped face is stopped by the embeddings alone.** With embeddings that cannot",
        f"  tell the two people apart, {rate['face swap, alike']} pass: the switch from a photo to",
        "  a head in the same place breaks no other check. All of this defence rests on",
        "  `min_key_frame_similarity`, which nobody has measured on turned faces.",
        "- **Single frames decide.** A noisy frame can look like the furthest one of a turn,",
        "  although the steps around it rarely look gradual:",
        f"  a still print reaches {_pct(still.rate)} accepted when the noise is",
        f"  {_level('still', still.level)}% of the eye distance. The noise here is independent in",
        "  every frame; errors that last several frames would behave differently.",
        "  Noise hurts people more: a noisy frame on the way out can split one turn in two,",
        "  which the evaluator refuses, and the recorder then stops too early. That cut the last",
        "  turn off in",
        f"  {results.cut_short} of {nominal} nominal performances.",
        "",
    ]


def _method() -> list[str]:
    s = NOMINAL
    return [
        "## Method",
        "",
        "- **Real code.** The recorder of the vision service chooses the key frames and the end",
        "  of the capture, and the Python evaluator judges the trace, with the shipped limits.",
        "  The check is switched on in memory for the simulation only. The quality gate, the",
        "  matcher and the lockout do not run: a door would also apply them.",
        "- **Head.** Five points around a mean head with an eye distance of 64 mm and a nose",
        "  28 mm in front of the eyes, varied by a few millimetres and slightly asymmetric. It",
        "  turns about an axis 90 mm behind the eyes, nodding a little, and sways 3 mm.",
        f"- **Nominal style.** {TURNS} turns of {s.angle_deg:g} degrees at {s.speed_deg_s:g}",
        f"  degrees per second, {s.fps:g} frames per second, {s.distance_mm:g} mm from the",
        f"  camera; landmark noise of {100 * s.noise:g}% of the eye distance plus",
        f"  {s.pixel_noise:g} px; the head comes back to within {s.return_sd_deg:g} degrees and",
        f"  starts within {START_SD_DEG:g} degrees of frontal (standard deviations). The number of",
        "  turns is `challenge_turns` in the policy, unmeasured like the limits.",
        "- **Camera.** An ideal 640x480 pinhole with a field of view of 60 degrees: no lens",
        "  distortion, blur or exposure. The time between frames varies by "
        f"{100 * s.jitter:g}% (standard",
        "  deviation), except in the table of the cost.",
        "- **Detector.** Always finds the face, with independent Gaussian noise in every frame,",
        f"  except outside the image or, for pictures, past {MAX_VIEW_DEG:g} degrees at the eyes.",
        "  Real errors are correlated, grow on turned faces and depend on the model; none of",
        "  this was measured. The size of the noise is the assumption that matters most here.",
        "- **Pictures.** Life size, showing the same model head. A bent one follows a cylinder",
        "  with a vertical axis. Videos start with the capture, the best case for the attacker.",
        "- **Random streams.** Each trial has its own, and a sweep uses the same ones at every",
        "  level, so neighbouring levels compare the same people. The same condition in two",
        "  tables uses different ones, so its rates differ by sampling.",
    ]


# --- chart (SVG) ------------------------------------------------------------------------------

PANEL_WIDTH, PANEL_HEIGHT = 340, 250
LEFT, RIGHT, TOP, BOTTOM = 48, 14, 34, 46
# The colours of docs/figures/roc.svg: blue for people, orange for attacks.
STYLE = """
.surface { fill: #fcfcfb; }
.grid { stroke: #e4e3df; stroke-width: 1; }
.tick { fill: #52514e; font: 11px system-ui, sans-serif; }
.name { fill: #0b0b0b; font: 600 12px system-ui, sans-serif; }
.series { fill: none; stroke-width: 2; stroke-linejoin: round; }
.band { stroke: none; opacity: 0.2; }
.s0 { stroke: #2a78d6; } .s1 { stroke: #eb6834; }
.f0 { fill: #2a78d6; } .f1 { fill: #eb6834; }
@media (prefers-color-scheme: dark) {
  .surface { fill: #1a1a19; }
  .grid { stroke: #3a3936; }
  .tick { fill: #c3c2b7; }
  .name { fill: #f0efec; }
  .s0 { stroke: #3987e5; } .s1 { stroke: #d95926; }
  .f0 { fill: #3987e5; } .f1 { fill: #d95926; }
}
"""


def chart_svg(results: Results) -> str:
    genuine = {sweep.name: sweep for sweep in results.genuine}
    bend = next(s for s in results.attack_sweeps if s.name == ATTACK_SWEEPS[0][0])
    panels = [(genuine[name], 0) for name in ("angle_deg", "noise", "fps")] + [(bend, 1)]
    width, height = 2 * PANEL_WIDTH, math.ceil(len(panels) / 2) * PANEL_HEIGHT
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Simulated acceptance of the liveness challenge</title>',
        '<desc id="desc">Share of simulated captures accepted, with 95% intervals. '
        "Three panels show genuine performances and one shows an attack.</desc>",
        f"<style>{STYLE}</style>",
        f'<rect class="surface" width="{width}" height="{height}"/>',
    ]
    for n, (sweep, series) in enumerate(panels):
        parts.append(
            f'<g transform="translate({n % 2 * PANEL_WIDTH} {n // 2 * PANEL_HEIGHT})">'
            + "".join(_panel(sweep, series))
            + "</g>"
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _panel(sweep: Sweep, series: int) -> Sequence[str]:
    """Acceptance per level; the levels are evenly spaced, as in the tables."""
    bottom, right = PANEL_HEIGHT - BOTTOM, PANEL_WIDTH - RIGHT
    step = (right - LEFT - 16) / (len(sweep.outcomes) - 1)
    xs = [LEFT + 8 + n * step for n in range(len(sweep.outcomes))]

    def y(rate: float) -> float:
        return TOP + (1 - rate) * (bottom - TOP)

    kind = "attack" if series else "genuine"
    parts = [f'<text class="name" x="{LEFT}" y="18">{escape(sweep.title)} ({kind})</text>']
    for rate in (0.0, 0.5, 1.0):
        parts.append(
            f'<line class="grid" x1="{LEFT}" y1="{y(rate):.1f}" x2="{right}" y2="{y(rate):.1f}"/>'
            f'<text class="tick" x="{LEFT - 6}" y="{y(rate) + 4:.1f}" text-anchor="end">'
            f"{100 * rate:g}%</text>"
        )
    bounds = [wilson_interval(o.accepted, o.trials) for o in sweep.outcomes]
    upper = [f"{x:.1f},{y(high):.1f}" for x, (_, high) in zip(xs, bounds, strict=True)]
    lower = [f"{x:.1f},{y(low):.1f}" for x, (low, _) in zip(xs, bounds, strict=True)]
    middle = [f"{x:.1f},{y(o.rate):.1f}" for x, o in zip(xs, sweep.outcomes, strict=True)]
    parts += [
        f'<polygon class="band f{series}" points="{" ".join([*upper, *lower[::-1]])}"/>',
        f'<polyline class="series s{series}" points="{" ".join(middle)}"/>',
    ]
    for x, o in zip(xs, sweep.outcomes, strict=True):
        parts.append(
            f'<circle class="f{series}" cx="{x:.1f}" cy="{y(o.rate):.1f}" r="3"/>'
            f'<text class="tick" x="{x:.1f}" y="{bottom + 16}" text-anchor="middle">'
            f"{_level(sweep.name, o.level)}</text>"
        )
    parts.append(
        f'<text class="tick" x="{(LEFT + right) / 2:.1f}" y="{bottom + 34}" '
        f'text-anchor="middle">{escape(sweep.axis)}</text>'
    )
    return parts
