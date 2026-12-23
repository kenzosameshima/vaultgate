# VaultGate

[![ci](https://github.com/kenzosameshima/vaultgate/actions/workflows/ci.yml/badge.svg)](https://github.com/kenzosameshima/vaultgate/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Real-time face identification and authentication with three-level access
control, built as a small polyglot system: **C++20** for vision, **Rust** for
the trusted decision core, **Python** for the reference pipeline, evaluation and
tooling.

> **Status: Phase 3 complete.** Phase 1 delivered the protobuf contract, the
> five-phase reference pipeline behind a gRPC vision service, the access
> policy, the encrypted template vault, the audit chain, the `vaultgate` CLI
> and the LFW evaluation. Phase 2 ported the decision core to Rust
> (`vaultgate-core`), proven equivalent to the Python reference. Phase 3 ported
> the vision service to C++ (`vaultgate-vision`), now the default: it matches the
> Python reference on LFW ([`docs/parity.md`](docs/parity.md)) and is tested end to
> end with the Rust core. Nothing below is claimed to work until the roadmap marks it done.

## Why

The scenario: a maximum-security vault at the Ministry of the Environment holds
records on toxins that could cause a global catastrophe if they leaked. Access
is split into three levels:

| Level | Who                                   | Matching mode                          |
| ----- | ------------------------------------- | -------------------------------------- |
| 1     | Staff with general clearance          | identification (1:N)                   |
| 2     | Directors of specific divisions       | identification (1:N), stricter threshold |
| 3     | The Minister only                     | verification (1:1) against a claimed ID |

The project started as a university assignment on image processing and
computer vision, and is rebuilt here to production-grade engineering
standards: explicit trust boundaries, fail-closed behaviour, tamper-evident
auditing and an honest quantitative evaluation.

## Architecture

```mermaid
flowchart LR
    cam[Camera] --> vision["Vision service (C++20)<br/>acquire, preprocess, detect,<br/>embed, liveness"]
    vision -- "VisionEvidence (protobuf)" --> core["Decision core (Rust)<br/>policy per level, thresholds,<br/>lockout, encrypted vault, audit chain"]
    core --> door["Door actuator (simulated)"]
    core --> py["Python<br/>admin API, evaluation, reports"]
```

Design principles (the reasoning behind each is recorded in
[`docs/adr/`](docs/adr/); the threats they answer, in the
[threat model](docs/threat-model.md)):

1. **Perception is untrusted evidence; decisions live in a small trusted core.**
   The vision service only reports an embedding, liveness measurements and quality
   metrics. The core decides.
2. **Fail closed.** Any error, timeout, missing camera, inconclusive liveness or
   unavailable database denies access and writes an audit record.
3. **Level 3 is 1:1 verification.** The user claims an identity and the system
   only checks that one template; false accepts in 1:N grow with the gallery.
4. **Per-level thresholds, versioned as configuration**, favouring a low false
   accept rate over convenience at higher levels.
5. **Biometric data is sensitive (LGPD).** Only embeddings are stored,
   encrypted at rest. No face images are stored or committed.
6. **Tamper-evident audit.** Every authentication event is hash-chained and
   verifiable with a dedicated tool.
7. **One contract between components.** Separate processes talk protobuf over
   loopback TCP (gRPC); no FFI as the primary mechanism.

The image-processing pipeline follows the five classic phases, each one a
separate module behind an interface: **acquisition → preprocessing →
segmentation (face detection) → feature extraction → classification and
interpretation**.

## Reference pipeline

| Phase | Module (`py/src/vaultgate/pipeline/`) | Interface | Implementations |
| ----- | ------------------------------------- | --------- | --------------- |
| 1. Acquisition | `acquisition.py` | `FrameSource` | webcam, image file, directory |
| 2. Preprocessing | `preprocessing.py` | `Preprocessor`, `FaceAligner` | gamma, denoising, CLAHE; 5-point landmark alignment |
| 3. Segmentation | `segmentation.py` | `Detector` | Haar cascade, YuNet |
| 4. Features | `features.py` | `Embedder` | LBPH, Eigenfaces (PCA), SFace |
| 5. Classification | `classification.py` | `Matcher`, `Score`, `Threshold` | cosine similarity, chi-square and Euclidean distances; 1:N ranking, 1:1 verification |

Interpretation (turning scores into an access decision) belongs to the access
policy. Alignment needs the landmarks found in phase 3, so it runs right after
detection; quality metrics and the liveness interface sit alongside.

- **Configuration, not code, picks the technique.** `config/pipeline.yaml`
  (YuNet + SFace) and `config/pipeline.classic.yaml` (Haar + LBPH) are validated
  strictly: unknown keys and out-of-range values are errors.
- **Every score declares its direction.** Each metric says whether higher or
  lower means more similar, thresholds only accept scores of their own metric,
  and `config/thresholds.yaml` must state a direction that agrees with the
  metric. Thresholds are calibrated per technique (model and detector), with
  their status (`calibrated`, `provisional`, `uncalibrated`) and source.
- **Exactly one face or no embedding.** Zero or several faces produce evidence
  with the face count and nothing to match.
- **Pinned models.** YuNet and SFace weights are downloaded by
  `uv run tasks.py fetch-models`, verified against SHA-256 pins in
  `config/models.yaml`, and verified again on every load. See
  [`docs/licenses.md`](docs/licenses.md).
- OpenCV is pinned to 4.x on purpose: 5.0 moved the Haar cascade classifier out
  of the main package.

## Access policy

`vaultgate.policy.PolicyEngine.decide(request, gallery, lockouts)` is a pure,
deterministic function: the clock is injected, there is no I/O, and the
lockout state goes in and comes out as an immutable value. Requests pass an
ordered list of gates, and the first one that fails denies with an explicit
reason:

1. valid level and station; not locked out for (station, claimed user);
   level 3 requires a claimed identity;
2. evidence present, from this station, captured within the allowed age;
3. exactly one face, a usable embedding, the quality gate;
4. liveness where the level requires it: a random head-turn challenge that the
   core issues and scores. Levels 2 and 3 in `config/policy.yaml` also require a
   second factor, which does not exist yet, so they deny today;
5. a calibrated operating point for this technique at this level;
6. 1:1 verification against the claim, or 1:N identification with a minimum
   top-1/top-2 margin;
7. the matched user's clearance covers the requested level.

Any exception becomes an `INTERNAL_ERROR` denial with the lockout state
unchanged. Repeated credential failures lock (station, user) with exponential
backoff. The configuration is refused at startup if a higher level would be
more permissive than a lower one. Besides table tests, property-based tests
(Hypothesis) check that access is never granted above the user's clearance,
that any injected fault denies, and that decisions are deterministic.

## Template vault, audit chain and CLI

Everything the decision core keeps lives in one local SQLite database
(`data/db/vaultgate.db`) and one key file (`data/keys/templates.key`), both
ignored by git.

- **Templates are encrypted at rest.** Each embedding is its own AES-256-GCM
  record under a fresh random nonce, with the user, the technique and the key
  version as associated data: a record moved to another user or model fails
  authentication instead of matching. Templates are decrypted only into memory.
  No face image is ever stored.
- **Every attempt is audited before it is answered.** An attempt reads the
  lockout state, decides, and writes its audit record and the new lockout state
  in one `BEGIN IMMEDIATE` transaction; if that cannot commit, the attempt is
  denied. Lockouts therefore hold across processes. Enrolments are audited too,
  without their templates.
- **The audit log is a hash chain.** Each record is canonical JSON carrying the
  SHA-256 of its predecessor; `vaultgate audit verify` reports the first
  edited, missing or reordered record. It cannot detect a dropped tail or a
  full rewrite (see the [threat model](docs/threat-model.md), T16).

```bash
uv run vaultgate init                                    # key (created once, never overwritten) and database
uv run vaultgate enrol ana --clearance general --images path/to/ana/   # or the configured camera
uv run tasks.py serve                                    # C++ vision service, in another terminal
uv run vaultgate authenticate --station door-1 --level general         # exit 0 only when granted
uv run vaultgate authenticate --station door-1 --level minister --claim ana
uv run vaultgate unlock --station door-1 --claim ana                   # or --anonymous for unclaimed attempts
uv run vaultgate remove ana                                            # asks for the user id; --yes skips that
uv run vaultgate audit verify
```

Enrolment keeps only frames with exactly one face that passes the policy's
quality gate. Levels 2 and 3 require a second factor besides liveness, and none
exists yet, so they deny.

When the policy asks for the liveness challenge, `authenticate` shows the head turns
to make on standard error before the capture starts, in English or, with
`--language pt`, in Portuguese, and records them in the audit log.
The shipped policy asks nobody yet: the check is not calibrated, and level 1 does not
require it
([ADR 0013](docs/adr/0013-liveness-is-a-head-turn-challenge-scored-by-the-core.md)).

A challenge that is shown and never answered (the capture failed, or the process was
stopped) is not a failure, but after `max_unanswered_challenges` of them within the
lockout window the next attempt is `LOCKED_OUT` until the oldest expires.

`unlock` clears exactly one lockout, with its unanswered challenges; a user locked at
a station stays locked there for unclaimed attempts too, until their own key is
unlocked. `remove`
erases the user and every template from the database file, but the audit log
keeps the user id, and so do any lockouts. Both are audited. There is no
administrator authentication: whoever can open the database file can run them
(threat model, T14, T23 and T24).

## Rust decision core

`vaultgate-core` (in `core/`) is the trusted decision core in Rust: the access
policy, the template vault, the audit chain and the access controller, plus a
command line that reads the same configuration, key and database as the Python
CLI and prints the same lines with the same exit status.

```bash
cargo build --manifest-path core/Cargo.toml
core/target/debug/vaultgate-core authenticate --station door-1 --level general
core/target/debug/vaultgate-core audit verify
```

Enrolment stays in Python, next to the reference pipeline. The two
implementations are kept equivalent three ways ([ADR 0010](docs/adr/0010-equivalence-of-the-python-and-rust-cores.md)):

- **Decision vectors.** `proto/testdata/decisions.json` holds 439 vectors (482
  steps) generated by the Python policy; the Rust engine must reproduce every
  decision record and lockout state. `challenge_issue.json` does the same for when a
  liveness challenge is issued and the words that show it.
- **Database fixtures.** Each side commits the rows of a database it wrote
  (encrypted templates, audit chain, lockouts) and must read the other's.
- **Differential test.** The Python CLI and the Rust binary run the same
  scenario against the same vision service, from copies of one enrolled
  database: same output, same exit status, equivalent audit records, and each
  verifies the other's chain. It runs in the Rust CI job.

## Evaluation

`uv run tasks.py eval` downloads LFW once (about 180 MB, pinned by size and
SHA-256 in `config/datasets.yaml`), runs both techniques on the View 2 protocol
and on a synthetic stress set, and regenerates [`docs/metrics.md`](docs/metrics.md)
and the ROC chart. On the 6000 LFW pairs:

| Technique | EER | 10-fold accuracy | At the policy's threshold |
| --------- | --- | ---------------- | ------------------------- |
| YuNet + SFace | 0.87% | 99.32% ± 0.38% | FAR 0.067% (95% upper bound 0.24%), FRR 1.67% |
| Haar + LBPH | 36.5% | 64.2% ± 1.5% | not usable: no level can select it |

- Thresholds are calibrated per FAR target only when the sample supports it
  (rule of three), so LFW's 3000 impostor pairs stop at 1e-3; every level uses
  the strictest measured point.
- Under blur, low light, occlusion and rotation the matcher's FAR stayed at or
  below 0.3% (one in 300 probes); degradations cost FRR. The quality gate rejects
  about 11% of clean LFW photos, mostly turned faces, and is left as it is until
  it can be tuned on captures from the door camera.
- Not measured: presentation attacks, open-set 1:N identification over a
  gallery, demographic differentials, real cameras at a door.

## Repository layout

```
proto/     protobuf contract, the single source of truth
vision/    C++20 vision service (CMake + vcpkg + GoogleTest)
core/      Rust decision core (cargo workspace)
py/        Python reference pipeline, evaluation, admin tooling, tests
scripts/   cross-platform repository utilities
docs/      threat model, ADRs, licenses, metrics
data/      local only, ignored by git: models, datasets, databases, keys
tasks.py   task runner (no make, no bash)
```

## Getting started

Prerequisites:

- [uv](https://docs.astral.sh/uv/) (it installs the pinned Python 3.13 itself)
- Optional, for the Rust core: [rustup](https://rustup.rs/); the toolchain is
  pinned in `rust-toolchain.toml`
- Optional, for the C++ vision service: CMake 3.25+, a C++20 compiler and
  [vcpkg](https://vcpkg.io/) (`VCPKG_ROOT`). On Windows, the Visual Studio
  Build Tools copies of CMake and vcpkg are detected automatically.

```bash
uv run tasks.py setup    # locked Python env, bindings, pinned models (~39 MB), vault key, git hooks
uv run tasks.py test     # Python, Rust and C++ tests (missing toolchains are skipped)
uv run tasks.py lint     # every pre-commit hook on all files, plus cargo clippy
uv run tasks.py ci       # lint + tests, with missing toolchains treated as errors
uv run tasks.py proto    # regenerate the Python bindings after editing proto/
uv run tasks.py eval     # LFW evaluation (downloads ~180 MB once); rewrites docs/metrics.md
```

### Vision service

`vaultgate-vision`, in C++, is the default implementation of the `VisionService`
gRPC contract (modern profile only, no synthetic source). It reads
`config/pipeline.yaml` and the pinned models, and refuses any host that is not a
literal loopback address. Options after `serve` go to the binary; without a build,
`serve` fails instead of falling back to another implementation:

```bash
uv run tasks.py build-vision
uv run tasks.py serve --config config/pipeline.yaml --port 50051
```

The Python service is the reference
([ADR 0012](docs/adr/0012-the-cpp-vision-service-is-the-default.md)): it serves the
same contract and also runs where no C++ toolchain is installed. The `pipeline`
source runs the reference pipeline on the configured camera or images;
`synthetic` returns deterministic fake evidence for wiring and tests, tagged with a model id that has no thresholds,
so it can never grant access.

```bash
uv run python -m vaultgate.vision_service --source pipeline --config config/pipeline.yaml
uv run python -m vaultgate.vision_service --source synthetic --port 50051
```

The client (`vaultgate.vision_service.VisionClient`) sends a fresh 32-byte
nonce with every request, enforces a deadline, rejects evidence that does not
echo its nonce and station, and turns every failure into a typed error that
the policy maps to a denial. See [`proto/README.md`](proto/README.md) for the
contract rules.

Two checks keep the services equivalent. `uv run tasks.py parity` runs both
pipelines over the LFW pairs and writes [`docs/parity.md`](docs/parity.md). The
end-to-end test, part of `uv run tasks.py test --only cpp`, enrols a drawn face and
runs one scenario through every combination of C++ or Python vision and Rust or
Python core: same answers, same exit status, equivalent audit records.

## Roadmap

- **Phase 1: foundation and reference pipeline**
  - [x] Repository foundation: tooling, hooks, CI, Rust and C++ scaffolds
  - [x] Protobuf contract and code generation (Python, Rust), minimal gRPC vision service
  - [x] Python reference pipeline: five phases behind interfaces, validated YAML config,
        per-technique calibration, pinned models
  - [x] Access policy: three levels, 1:1 at level 3, margin, lockout, fail-closed
  - [x] Encrypted template vault, audit chain, enrol and authenticate CLI
  - [x] Evaluation harness: LFW and synthetic stress sets, FAR/FRR/EER, ROC, confusion matrices
  - [x] Threat model and architecture decision records
- [x] **Phase 2:** Rust decision core, validated against the Python reference
  (decision vectors, shared database format, differential CLI test)
- [x] **Phase 3:** C++ vision service replacing the Python v0, with differential tests
  - [x] Pipeline in C++: acquisition, preprocessing, YuNet, alignment, SFace, quality and the
        orchestrator, read from the same YAML and checked against shared vectors
        (modern profile only; [ADR 0011](docs/adr/0011-the-cpp-vision-service-runs-the-modern-profile-only.md))
  - [x] gRPC `VisionService` in C++ and embedding parity with the Python pipeline on LFW
  - [x] C++ service as the default, with an end-to-end differential test
- **Phase 4:** real liveness detection, admin panel, PDF/CSV reports
- **Phase 5:** hardening, end-to-end latency benchmarks, failure behaviour, v1.0

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow, commit conventions,
quality gates and privacy rules.

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party
models and datasets are downloaded on demand and keep their own licenses.
