# Liveness evaluation (simulated)

> **These are simulated geometry results, not measurements.** No person, camera, print,
> screen or mask was involved: a simple 3D head is projected onto an ideal camera, and
> every spread is an assumption. They cannot justify changing the `status` of the
> liveness check to `calibrated`, or any limit in `config/policy.yaml`: only consented
> captures and physical attacks can (ADR 0013).
>
> **Embedding similarity on turned faces is not simulated.** In this page a face always
> matches itself and never matches another one, whatever the pose. Nothing here says
> whether real embeddings of a turned face stay above `min_key_frame_similarity`.

Generated; do not edit by hand. The method and its assumptions are at the end. To
reproduce the page:

```sh
uv run python -m vaultgate.evaluation.liveness --trials 400 --seed 20261222
```

- **Code**: vaultgate 0.1.0
- **Limits**: `config/policy.yaml` version 2026.12.4, status `uncalibrated`
- **Trials**: 400 per condition, seed 20261222. Intervals are 95%
  Wilson score intervals: they cover the sampling of the simulation, not its realism.

![Acceptance against turn angle, landmark noise, frame rate and bend](figures/liveness.svg)

The levels in the chart are evenly spaced, not to scale. The bands are the intervals.

## Genuine performances

One value varies per table; the others stay at the nominal style (see Method). A
refusal here is a person turned away.

### Turn angle

| Degrees | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 10 | 8 of 400 | 2.0% | 1.0% to 3.9% | the turns are not the ones of the challenge (372) |
| 15 | 115 of 400 | 28.7% | 24.5% to 33.4% | the turns are not the ones of the challenge (253) |
| 17.5 | 202 of 400 | 50.5% | 45.6% to 55.4% | the turns are not the ones of the challenge (152) |
| 20 | 286 of 400 | 71.5% | 66.9% to 75.7% | the turns are not the ones of the challenge (78) |
| 22.5 | 347 of 400 | 86.8% | 83.1% to 89.7% | the turns are not the ones of the challenge (27) |
| 25 | 374 of 400 | 93.5% | 90.6% to 95.5% | a turn is not gradual (9) |
| 30 | 386 of 400 | 96.5% | 94.2% to 97.9% | the capture does not start and end frontal (9) |
| 40 | 394 of 400 | 98.5% | 96.8% to 99.3% | the capture does not start and end frontal (4) |
| 50 | 374 of 400 | 93.5% | 90.6% to 95.5% | the face geometry is degenerate (19) |

### Landmark noise

| % of the eye distance | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 0 | 399 of 400 | 99.8% | 98.6% to 100.0% | the capture does not start and end frontal (1) |
| 1 | 399 of 400 | 99.8% | 98.6% to 100.0% | the capture does not start and end frontal (1) |
| 2 | 390 of 400 | 97.5% | 95.5% to 98.6% | the capture does not start and end frontal (9) |
| 3 | 348 of 400 | 87.0% | 83.3% to 89.9% | the turns are not the ones of the challenge (28) |
| 4 | 207 of 400 | 51.7% | 46.9% to 56.6% | the turns are not the ones of the challenge (147) |
| 6 | 18 of 400 | 4.5% | 2.9% to 7.0% | the turns are not the ones of the challenge (299) |
| 8 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (278) |

### Frame rate

| Analysed frames per second | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 3 | 0 of 400 | 0.0% | 0.0% to 1.0% | the capture has a gap (400) |
| 4 | 0 of 400 | 0.0% | 0.0% to 1.0% | the capture has a gap (400) |
| 5 | 212 of 400 | 53.0% | 48.1% to 57.8% | a turn is not gradual (169) |
| 7.5 | 354 of 400 | 88.5% | 85.0% to 91.3% | a turn is not gradual (33) |
| 10 | 380 of 400 | 95.0% | 92.4% to 96.7% | the capture does not start and end frontal (14) |
| 15 | 384 of 400 | 96.0% | 93.6% to 97.5% | the capture does not start and end frontal (13) |
| 30 | 386 of 400 | 96.5% | 94.2% to 97.9% | the capture does not start and end frontal (9) |

### Turn speed

| Mean degrees per second | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 15 | 6 of 400 | 1.5% | 0.7% to 3.2% | the capture does not start and end frontal (217) |
| 30 | 377 of 400 | 94.2% | 91.5% to 96.1% | the capture does not start and end frontal (12) |
| 60 | 381 of 400 | 95.2% | 92.7% to 96.9% | the capture does not start and end frontal (11) |
| 120 | 368 of 400 | 92.0% | 88.9% to 94.3% | a turn is not gradual (13) |
| 240 | 147 of 400 | 36.8% | 32.2% to 41.6% | a turn is not gradual (240) |
| 480 | 8 of 400 | 2.0% | 1.0% to 3.9% | a turn is not gradual (377) |

### Distance

| Mm | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 300 | 384 of 400 | 96.0% | 93.6% to 97.5% | the capture does not start and end frontal (16) |
| 450 | 386 of 400 | 96.5% | 94.2% to 97.9% | the capture does not start and end frontal (13) |
| 600 | 383 of 400 | 95.8% | 93.3% to 97.3% | the capture does not start and end frontal (12) |
| 900 | 379 of 400 | 94.8% | 92.1% to 96.5% | the capture does not start and end frontal (12) |
| 1200 | 309 of 400 | 77.2% | 72.9% to 81.1% | the face geometry is degenerate (59) |
| 1500 | 37 of 400 | 9.2% | 6.8% to 12.5% | the face geometry is degenerate (362) |
| 1800 | 0 of 400 | 0.0% | 0.0% to 1.0% | the face geometry is degenerate (400) |

### Imperfect return

| Degrees, standard deviation | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 0 | 395 of 400 | 98.8% | 97.1% to 99.5% | the turns are not the ones of the challenge (2) |
| 2 | 388 of 400 | 97.0% | 94.8% to 98.3% | the capture does not start and end frontal (8) |
| 4 | 360 of 400 | 90.0% | 86.7% to 92.6% | the capture does not start and end frontal (27) |
| 6 | 299 of 400 | 74.8% | 70.3% to 78.8% | the capture does not start and end frontal (69) |
| 8 | 235 of 400 | 58.8% | 53.9% to 63.5% | the capture does not start and end frontal (117) |
| 12 | 140 of 400 | 35.0% | 30.5% to 39.8% | the capture does not start and end frontal (178) |

### Head turned at the start

| Degrees | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 0 | 389 of 400 | 97.2% | 95.1% to 98.5% | the capture does not start and end frontal (9) |
| 5 | 372 of 400 | 93.0% | 90.1% to 95.1% | the capture does not start and end frontal (26) |
| 10 | 267 of 400 | 66.8% | 62.0% to 71.2% | the capture does not start and end frontal (132) |
| 15 | 127 of 400 | 31.8% | 27.4% to 36.5% | the capture does not start and end frontal (271) |
| 20 | 27 of 400 | 6.8% | 4.7% to 9.6% | the capture does not start and end frontal (362) |

### Turns in the challenge

| Turns | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 1 | 388 of 400 | 97.0% | 94.8% to 98.3% | the capture does not start and end frontal (8) |
| 2 | 393 of 400 | 98.2% | 96.4% to 99.1% | the capture does not start and end frontal (6) |
| 3 | 389 of 400 | 97.2% | 95.1% to 98.5% | the capture does not start and end frontal (8) |
| 4 | 386 of 400 | 96.5% | 94.2% to 97.9% | the capture does not start and end frontal (13) |
| 5 | 385 of 400 | 96.2% | 93.9% to 97.7% | the capture does not start and end frontal (11) |

### What asking for a gradual turn costs

No step between two frames may exceed 0.75 of its turn (`max_step_share`), or a
hard cut between photos would pass. A head that turns too fast for the frame rate
looks the same as a cut. Each cell is the rate accepted and, in brackets, the rate for
the same captures without this limit; the difference is what it costs. Frames are
evenly spaced here, and 4 per second is the slowest rate `max_frame_gap_ms` allows.

| Mean degrees per second | 4 fps | 5 fps | 7.5 fps | 10 fps | 15 fps | 30 fps |
| --- | --- | --- | --- | --- | --- | --- |
| 30 | 86.5% (94.5%) | 93.0% (95.5%) | 97.0% (97.5%) | 96.2% (96.2%) | 93.8% (93.8%) | 89.0% (89.0%) |
| 60 | 18.5% (94.8%) | 46.5% (94.8%) | 89.2% (96.8%) | 95.2% (97.2%) | 96.5% (96.8%) | 97.0% (97.0%) |
| 90 | 2.0% (95.5%) | 8.8% (95.0%) | 56.0% (97.5%) | 84.5% (97.0%) | 95.5% (96.5%) | 97.8% (97.8%) |
| 120 | 0.0% (91.8%) | 2.2% (93.8%) | 20.5% (96.5%) | 61.0% (96.0%) | 90.0% (96.0%) | 97.8% (97.8%) |
| 240 | 0.0% (86.0%) | 0.0% (89.2%) | 0.0% (94.8%) | 1.8% (96.0%) | 28.2% (96.5%) | 94.0% (98.0%) |

## Attacks

The attacker sees the challenge: pictures that move do so in the directions asked, at
the pace of a head. Acceptance here means the liveness check would not
stop the attack. The largest shift is the 99th percentile over the trials of the
largest change of parallax in the capture; a turn needs `min_turn_shift`.

| Attack | How | Accepted | Rate | 95% interval | Largest shift | Most frequent refusal |
| --- | --- | --- | --- | --- | --- | --- |
| print still | Held in front of the camera | 0 of 400 | 0.0% | 0.0% to 1.0% | 0.139 | the turns are not the ones of the challenge (390) |
| print moved | Slid 100 mm sideways with each turn | 0 of 400 | 0.0% | 0.0% to 1.0% | 0.141 | the turns are not the ones of the challenge (386) |
| print tilted | Tilted 40 degrees up or down with each turn | 0 of 400 | 0.0% | 0.0% to 1.0% | 0.134 | the turns are not the ones of the challenge (387) |
| print rotated | Rotated 40 degrees in its own plane with each turn | 0 of 400 | 0.0% | 0.0% to 1.0% | 0.135 | the turns are not the ones of the challenge (388) |
| print turned | Turned 45 degrees with each turn | 0 of 400 | 0.0% | 0.0% to 1.0% | 0.170 | the turns are not the ones of the challenge (395) |
| print bent | Bent to an arc of 90 degrees and turned 45 degrees | 8 of 400 | 2.0% | 1.0% to 3.9% | 0.256 | the turns are not the ones of the challenge (360) |
| video, other challenge | Of the victim performing a different sequence | 0 of 400 | 0.0% | 0.0% to 1.0% | 0.558 | the turns are not the ones of the challenge (388) |
| video, same challenge | Of the victim performing the sequence asked | 385 of 400 | 96.2% | 93.9% to 97.7% | 0.552 | the capture does not start and end frontal (12) |
| hard cut | Between frontal, left and right photos of the victim on a screen, by hand | 1 of 400 | 0.2% | 0.0% to 1.4% | 0.515 | a turn is not gradual (397) |
| scrubbed video | Of the victim turning to each side, moved back and forth by hand | 395 of 400 | 98.8% | 97.1% to 99.5% | 0.526 | the capture does not start and end frontal (4) |
| face swap | Photo of the victim, the attacker's head for the turns, the photo again | 0 of 400 | 0.0% | 0.0% to 1.0% | 0.606 | the key frames do not show one person (364) |
| face swap, alike | The same, if the embeddings could not tell the two apart | 372 of 400 | 93.0% | 90.1% to 95.1% | 0.615 | the turns are not the ones of the challenge (24) |
| fabricated trace | Written by a compromised vision service | 400 of 400 | 100.0% | 99.0% to 100.0% | not measured | none refused |

### Bent print, turned 45 degrees

| Degrees of arc over the face | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 0 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (389) |
| 45 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (389) |
| 90 | 6 of 400 | 1.5% | 0.7% to 3.2% | the turns are not the ones of the challenge (360) |
| 120 | 28 of 400 | 7.0% | 4.9% to 9.9% | the turns are not the ones of the challenge (234) |
| 150 | 24 of 400 | 6.0% | 4.1% to 8.8% | a frame does not show exactly one face with landmarks (313) |
| 180 | 5 of 400 | 1.2% | 0.5% to 2.9% | a frame does not show exactly one face with landmarks (391) |
| 210 | 0 of 400 | 0.0% | 0.0% to 1.0% | a frame does not show exactly one face with landmarks (399) |

### Pictures moved through by hand

| Degrees between two neighbouring pictures | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 2 | 385 of 400 | 96.2% | 93.9% to 97.7% | the capture does not start and end frontal (7) |
| 5 | 383 of 400 | 95.8% | 93.3% to 97.3% | the capture does not start and end frontal (11) |
| 10 | 384 of 400 | 96.0% | 93.6% to 97.5% | the turns are not the ones of the challenge (9) |
| 15 | 344 of 400 | 86.0% | 82.3% to 89.1% | a turn is not gradual (33) |
| 30 | 0 of 400 | 0.0% | 0.0% to 1.0% | a turn is not gradual (399) |

### Flat print, turned

| Degrees | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 15 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (386) |
| 30 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (386) |
| 45 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (386) |
| 60 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (226) |
| 75 | 0 of 400 | 0.0% | 0.0% to 1.0% | the face geometry is degenerate (351) |

### Flat print, turned 60 degrees, near the camera

| Mm | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 120 | 1 of 400 | 0.2% | 0.0% to 1.4% | a frame does not show exactly one face with landmarks (262) |
| 150 | 3 of 400 | 0.8% | 0.3% to 2.2% | the turns are not the ones of the challenge (313) |
| 200 | 1 of 400 | 0.2% | 0.0% to 1.4% | the turns are not the ones of the challenge (306) |
| 300 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (297) |
| 600 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (212) |

### Still print, landmark noise

| % of the eye distance | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 0 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (400) |
| 1 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (400) |
| 2 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (392) |
| 3 | 1 of 400 | 0.2% | 0.0% to 1.4% | the turns are not the ones of the challenge (353) |
| 4 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (323) |
| 6 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (287) |
| 8 | 0 of 400 | 0.0% | 0.0% to 1.0% | the turns are not the ones of the challenge (279) |

### Matching video, screen turned away

| Degrees | Accepted | Rate | 95% interval | Most frequent refusal |
| --- | --- | --- | --- | --- |
| 0 | 383 of 400 | 95.8% | 93.3% to 97.3% | the capture does not start and end frontal (10) |
| 20 | 379 of 400 | 94.8% | 92.1% to 96.5% | the capture does not start and end frontal (10) |
| 40 | 339 of 400 | 84.8% | 80.9% to 87.9% | the capture does not start and end frontal (28) |
| 60 | 77 of 400 | 19.2% | 15.7% to 23.4% | the face geometry is degenerate (217) |
| 75 | 0 of 400 | 0.0% | 0.0% to 1.0% | the face geometry is degenerate (400) |

## Guessing the challenge

Chance that a video of a random sequence of the right length shows the sequence
asked. The second column is one try; the third is at least one success in the
3 tries before the lockout starts (`max_failures`). The
simulated rate also counts the refusals of a video that does match.

| Turns | One try | Before a lockout | Simulated, accepted | Rate | 95% interval |
| --- | --- | --- | --- | --- | --- |
| 1 | 50.0% | 87.5% | 198 of 400 | 49.5% | 44.6% to 54.4% |
| 2 | 25.0% | 57.8% | 106 of 400 | 26.5% | 22.4% to 31.0% |
| 3 | 12.5% | 33.0% | 43 of 400 | 10.8% | 8.1% to 14.2% |
| 4 | 6.2% | 17.6% | 19 of 400 | 4.8% | 3.1% to 7.3% |
| 5 | 3.1% | 9.1% | 10 of 400 | 2.5% | 1.4% to 4.5% |

This only bounds an attacker with one video of a whole sequence. One with a video of
every sequence, or who moves through a video by hand, reads the challenge and does not
guess.

## The current limits

What 1200 nominal performances measure, at the worst moment of each capture,
against the limit in `config/policy.yaml`. The rule was fixed before the run: a limit
*looks tight* when more than 1.0% of the performances break it, and
*looks loose* when 99% of them stay clear of it by a factor of 1.5. This
says where a real calibration should look first. It is not a proposal to change them.

| Limit | Value | 1st percentile | Median | 99th percentile | Beyond the limit | Assessment |
| --- | --- | --- | --- | --- | --- | --- |
| `max_duration_ms` | 10000 | 3991 | 5077 | 9976 | 0 of 1200 | no sign |
| `max_frame_gap_ms` | 250 | 72 | 75 | 79 | 0 of 1200 | looks loose |
| `max_movement` | 0.35 | 0.0527 | 0.0744 | 0.117 | 0 of 1200 | looks loose |
| `min_landmark_span_px` | 20 | 34.4 | 43.6 | 53.4 | 0 of 1200 | looks loose |
| `min_axis_sine` | 0.5 | 0.945 | 0.988 | 0.996 | 0 of 1200 | looks loose |
| `max_frontal_parallax` | 0.12 | 0.00492 | 0.0409 | 0.12 | 12 of 1200 | no sign |
| `max_return_shift` | 0.08 | 0.00245 | 0.0236 | 0.0921 | 19 of 1200 | looks tight |
| `min_turn_shift` | 0.15 | 0.18 | 0.293 | 0.433 | 0 of 1200 | no sign |
| `max_step_share` | 0.75 | 0.29 | 0.413 | 0.651 | 5 of 1200 | no sign |

- The assessment depends on the nominal style. The tables above show what happens
  away from it: limits that look loose here refuse slow cameras or distant subjects.
- `max_return_shift` and `max_frontal_parallax` are compared with single frames, so
  they act on the landmark noise as much as on the pose. The first frame counts twice:
  every shift in the capture is measured from it.
- `max_duration_ms` is also where the recorder stops, so no capture can exceed it. A
  performance that needs longer is cut and then refused for its turns or for not ending
  frontal. The recorder also waits until then when the head never settles close enough
  to its first frame.
- `max_step_share` ties the speed of a turn to the frame rate: see its cost above.
- `peak_tolerance` is not judged: the recorder embeds the furthest frame itself, so an
  honest service never uses the tolerance.
- `min_key_frame_similarity` is not judged: embeddings are not simulated.

## What the design cannot stop

- **A matching video** (96.2% accepted here). On a flat
  screen it has the parallax of the head it shows.
- **A video scrubbed by hand** (98.8% accepted here): the victim
  turning to each side, moved back and forth in the order asked. It needs neither a
  guess nor a recording of the right sequence, so the random challenge gives no
  protection against it.
- **A few more photos.** A hard cut between three photos is refused (0.2%
  accepted here, when noise makes a step look smaller than the turn). Photos
  15 degrees apart, one more on each side, reach 86.0%.
  The limit on the steps raises the effort of the attacker, no more.
- **A 3D mask or a bust.** It has the geometry of a head, so to this simulation it is a
  genuine performance; only the embeddings could tell, and they are made to match.
- **A compromised vision service** (100.0% accepted here). It can
  write any trace, and the core cannot tell.
- **A bent print**, in part: at best 7.0% accepted here, at an arc of
  120 degrees. A picture folded or moulded into relief moves towards a mask.
- **A flat print close to the camera**, rarely: at best 0.8% accepted
  here, at 150 mm. The parallax of a flat picture only stays constant from
  afar; up close, perspective moves it when the picture is turned. An enlarged print
  does the same from further away.
- **An interactive deepfake** on a screen or a virtual camera follows any challenge. It
  was not simulated.

Two more points for the calibration:

- **A swapped face is stopped by the embeddings alone.** With embeddings that cannot
  tell the two people apart, 93.0% pass: the switch from a photo to
  a head in the same place breaks no other check. All of this defence rests on
  `min_key_frame_similarity`, which nobody has measured on turned faces.
- **Single frames decide.** A noisy frame can look like the furthest one of a turn,
  although the steps around it rarely look gradual:
  a still print reaches 0.2% accepted when the noise is
  3% of the eye distance. The noise here is independent in
  every frame; errors that last several frames would behave differently.
  Noise hurts people more: a noisy frame on the way out can split one turn in two,
  which the evaluator refuses, and the recorder then stops too early. That cut the last
  turn off in
  1 of 1200 nominal performances.

## Method

- **Real code.** The recorder of the vision service chooses the key frames and the end
  of the capture, and the Python evaluator judges the trace, with the shipped limits.
  The check is switched on in memory for the simulation only. The quality gate, the
  matcher and the lockout do not run: a door would also apply them.
- **Head.** Five points around a mean head with an eye distance of 64 mm and a nose
  28 mm in front of the eyes, varied by a few millimetres and slightly asymmetric. It
  turns about an axis 90 mm behind the eyes, nodding a little, and sways 3 mm.
- **Nominal style.** 3 turns of 30 degrees at 60
  degrees per second, 15 frames per second, 600 mm from the
  camera; landmark noise of 2% of the eye distance plus
  0.5 px; the head comes back to within 2 degrees and
  starts within 3 degrees of frontal (standard deviations). The number of
  turns is `challenge_turns` in the policy, unmeasured like the limits.
- **Camera.** An ideal 640x480 pinhole with a field of view of 60 degrees: no lens
  distortion, blur or exposure. The time between frames varies by 5% (standard
  deviation), except in the table of the cost.
- **Detector.** Always finds the face, with independent Gaussian noise in every frame,
  except outside the image or, for pictures, past 80 degrees at the eyes.
  Real errors are correlated, grow on turned faces and depend on the model; none of
  this was measured. The size of the noise is the assumption that matters most here.
- **Pictures.** Life size, showing the same model head. A bent one follows a cylinder
  with a vertical axis. Videos start with the capture, the best case for the attacker.
- **Random streams.** Each trial has its own, and a sweep uses the same ones at every
  level, so neighbouring levels compare the same people. The same condition in two
  tables uses different ones, so its rates differ by sampling.
