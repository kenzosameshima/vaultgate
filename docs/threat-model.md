# Threat model

A living document: every pull request that changes a trust boundary, a
mitigation or a known limit updates it. Status values say what exists in the
code **today**, never what is planned.

- **implemented**: in the code and covered by tests.
- **planned (Mx)**: designed, scheduled for the named milestone.
- **not covered**: known gap with no mitigation in scope yet.

The decisions behind the main mitigations are recorded in
[`docs/adr/`](adr/): process isolation (0002), the fail-closed policy (0003),
1:1 at level 3 (0004), lockout keys (0005), template encryption (0006), the
audit chain (0007), threshold calibration (0008) and the liveness challenge (0013).

## Assets

| Asset                         | Why it matters                                             |
| ----------------------------- | ---------------------------------------------------------- |
| Access decisions              | A false accept opens the vault.                            |
| Face templates (embeddings)   | Biometric personal data (LGPD); cannot be revoked like a password. |
| Encryption key                | Decrypts every template.                                   |
| Audit log                     | Evidence of who entered, when, under which configuration.  |
| Model weights                 | A swapped model can make anyone match anyone.              |
| Thresholds and policy config  | A loosened threshold is a silent false-accept increase.    |

## Trust boundaries

```
 camera ──► vision service ──(gRPC, loopback)──► decision core ──► door actuator
            untrusted evidence                    trusted decision
                                                   │
                                     template vault, audit log, keys (local disk)
```

1. **Camera → vision service.** Frames are attacker-controlled: whoever stands
   at the door (or controls the video device) chooses the pixels.
2. **Vision service → decision core.** The core treats evidence as untrusted
   input: it validates every field and fails closed.
3. **Local disk.** Templates, keys and the audit log share the machine with the
   services.

## Adversaries

- **Impostor at the door**: shows a face, a photo, a screen or a mask.
- **Local unprivileged process**: can open loopback connections.
- **Compromised vision process**: arbitrary code inside the vision service.
- **Disk reader**: can read (and maybe write) files under `data/`.
- **Supply chain**: tampered model download or dependency.

## Threats and mitigations

| ID  | Threat | Mitigation | Status | Residual risk |
| --- | ------ | ---------- | ------ | ------------- |
| T1  | Presentation attack (photo, screen, mask) | Head-turn challenge drawn by the core from a cryptographic generator, and scored by it on the nose parallax, order, timing, gradual movement and identity of a trace; a score reported by the vision service is never used. Levels 2 and 3 also require a second factor, which does not exist, so they always deny | partial: denial implemented (M3b); scoring and issuing implemented (Phase 4) but uncalibrated, so it always denies and the core asks nobody for the challenge | Level 1 does not require liveness yet: a printed photo or a screen showing an enrolled level-1 user can pass. Once calibrated, the challenge will be required there because it stops prints, **but it does not stop a screen**: a hard cut between photos is refused, but a video of the victim scrubbed by hand or photos at a few more angles are not. A bent print, a mask, an interactive deepfake or a video of the right turns is not stopped either. Levels 2 and 3 stay closed until there is a second factor or a screen detection tested against real attacks. The limits are unmeasured. |
| T2  | Frame injection through a virtual camera (OBS, v4l2loopback) or a replaced device | Planned: device allow-list, active challenge bound to the request nonce | not covered | Software cannot prove a frame came from a physical sensor; hardware attestation is out of scope. |
| T3  | Replay of stale or recorded evidence over the wire | 32-byte nonce per request, echoed and compared in constant time; station must match | implemented (M2) | See T4. |
| T4  | Compromised vision process fabricates evidence | Process boundary; the core validates fields; the nonce only proves freshness of the *call*, not honesty of the *service*. A self-reported liveness score is ignored; the core draws the challenge and keeps it and its time of issue itself; a trace must echo it, start after it and end in the matched embedding | not covered | **The nonce does not protect against a compromised vision process**: it can echo any nonce with fabricated evidence, and write a consistent liveness trace for any challenge. Requires OS isolation and least privilege (Phase 5). |
| T5  | Rogue local process calls the vision service or the core | Loopback-only listeners, literal IPs only (Python service and the C++ `vaultgate-vision`) | implemented (M2, M7c for C++), partial | Plaintext loopback: any local user can call `Acquire`. Future: Unix sockets with file permissions or mTLS. |
| T6  | Another process binds the same port (hijack) | `SO_REUSEPORT` disabled; a taken port is a startup error (both services) | implemented (M2, M7c for C++) | — |
| T7  | Tampered or swapped model weights | SHA-256 pinned in `config/models.yaml`, checked on download and again on every load | implemented (M3a) | Pins are taken from the upstream Git LFS pointers; an upstream compromise before pinning is not detected. |
| T8  | False accepts growing with gallery size in 1:N | Level 3 is always 1:1 against a claimed identity (no claim: `CLAIM_REQUIRED`); a claim at levels 1 and 2 also switches to 1:1; per-level operating points; 1:N denied when the top-1/top-2 margin is below the level's minimum | implemented (M3b) | Unclaimed level 1 and 2 attempts still use 1:N, and the evaluation measures 1:1 pairs only: open-set identification over a gallery is not measured yet. Margins are in the metric's units and must be recalibrated with the thresholds. |
| T9  | Brute-force attempts at a station | Lockout after N counted failures (no match, liveness, level, stale evidence) inside a window, with exponential backoff up to a cap; the state is persisted and updated in the same `BEGIN IMMEDIATE` transaction as the audit record, so it holds across processes and concurrent attempts are serialized. Once a liveness challenge was issued, no face, several faces and low quality count as `LIVENESS_FAILED`. A challenge counts as unanswered from before it is shown until its attempt is decided; too many for one key inside the window and no other is issued until the oldest expires. The vision service embeds a bounded number of key frames, so constant movement does not make it time out | implemented (M3b, M3c; unanswered challenges in Phase 4) | Capture problems (no face, several faces, low quality) do not count when no challenge was issued, so an attacker can retry those freely; they never grant. An unavailable or slow vision service, or an attempt whose process is stopped, is not a failure; after a challenge it uses up one of the few that may go unanswered. Those add to the failures allowed: with the shipped numbers someone who can also stop the process sees 5 challenges in 5 minutes as one claimed user (2 failures, 3 unanswered) and 12 without a claim (9 and 3) before any lockout, at every station, and **a video of three turns suits one challenge in 8**. The limits and the number of turns are unmeasured and must be chosen together. Someone who can write the database can reset the lockout table, and anyone who can run `vaultgate unlock` gives a guesser a fresh set of attempts (T24); the unlock is audited. |
| T10 | Lockout used as denial of service against a legitimate user | Lockout keyed by **(station, claimed user)**, not by user alone; backoff capped; unclaimed attempts share a separate per-station key with a higher limit; `vaultgate unlock` clears one key at a time (a claimed user at a station, or that station's anonymous key), audited in the same transaction with the state it cleared | implemented (M3b; unlock in Phase 4) | An attacker at one station can still lock that user out **at that station** for the backoff window, and can lock unclaimed 1:N attempts at that station; after an unlock they can do it again. Once a level asks for the challenge, whoever can make captures fail or stop the process there can also keep a claimed user, or everyone who makes no claim, from being asked, by leaving 3 challenges unanswered every 5 minutes. For a claimed user that is no easier than failing 3 times in front of the camera, which anyone at the door can do, and it has no backoff; for unclaimed attempts it takes 3 instead of 10. A camera that fails by itself has the same effect for up to 5 minutes after it is repaired. Levels that ask for no challenge are not affected. Removing a user keeps their lockouts, so removal and re-enrolment does not lift one. |
| T11 | Misconfigured or incoherent thresholds | Score direction declared by every matcher and threshold; mismatches refused; a higher level may not use a more permissive threshold, a smaller margin or a weaker liveness requirement; the engine refuses to start otherwise; thresholds measured on LFW with their FAR, Wilson upper bound and pair counts, only where the rule of three allows | implemented (M3a, M3b, M4) | A coherent but too permissive configuration is still possible; every decision records the policy version and a SHA-256 of the configuration. LFW supports FAR targets down to 1e-3 only, and the FAR is measured on the pairs it was calibrated on. |
| T12 | Low-quality capture causes wrong matches | Quality metrics on every face; the policy gate denies blurred, badly exposed, low-contrast, small or turned faces, and unknown pose when required; enrolment holds templates to the same gate; the stress evaluation measures the gate and the matcher under blur, low light, occlusion and rotation | implemented (M3a, M3b, M3c, M4) | On LFW no stress condition raised the matcher's FAR above 0.3% (300 impostor probes each), so the gate mostly costs FRR; it also rejects 11% of clean photos (turned faces). Values stay as they are until door-camera captures can tune them. |
| T13 | Several faces in the frame (tailgating, coercion) | `face_count != 1` yields no embedding; the policy denies with `NO_FACE` or `MULTIPLE_FACES` | implemented (M3a, M3b) | Physical tailgating after the door opens is out of scope. |
| T21 | Storage failure mistaken for "unknown user" | The gallery interface signals absence with `None`; any exception is an `INTERNAL_ERROR` denial that leaves the lockout state unchanged (found by a property test) | implemented (M3b) | — |
| T22 | Stale evidence accepted (old frame, other station) | The policy checks the evidence station and that the capture time lies within the configured age and clock skew | implemented (M3b) | A compromised vision process can still forge both (see T4). |
| T14 | Template theft from disk | AES-256-GCM per record (`cryptography`), fresh random 96-bit nonce, key version field; the key is created once, never overwritten, owner-only on POSIX. `vaultgate remove` erases a user's templates from the database file: the file is rewritten (`VACUUM`), then the rows are deleted with `secure_delete`, so no free page or page slack keeps the ciphertext (tested) | implemented (M3c; removal in Phase 4) | **The key in `data/keys/` lives on the same disk as the ciphertext**: a full-disk reader gets both. On Windows the key file inherits the folder's ACL. OS keyring or DPAPI is future work. **Erasure stops at the database file**: the file system or an SSD may keep old blocks, including those of SQLite's deleted rollback journal; backups and copies are untouched; and all users share one key, so removal cannot destroy a key to make such remains unreadable. VaultGate never enables WAL; if someone does, old frames stay in the `-wal` file until a checkpoint truncates it. |
| T15 | Template swap between users or techniques | User id, model id, detector id and key version bound as AEAD associated data; a moved record fails authentication, which the policy turns into `INTERNAL_ERROR` | implemented (M3c) | Deleting a user's templates behind VaultGate's back is not detected (it only denies that user); `vaultgate remove` leaves a `removal` record, so an enrolled user missing from the vault with no such record points to it. |
| T16 | Audit log tampering | SHA-256 hash chain over canonical JSON; `vaultgate audit verify` reports the first edited, missing or reordered record | implemented (M3c) | **The chain detects edits but not truncation of the tail or a full rewrite** by someone who can write the file and recompute hashes; a test pins this limit. Future: signed checkpoints or external anchoring. |
| T17 | Grant without an audit record | Decision, audit record and lockout state commit in one transaction before the decision is returned; any failure in it denies with `INTERNAL_ERROR` | implemented (M3c) | A denial that cannot be written is only logged to stderr. |
| T18 | Insecure development profile left enabled | No such profile exists: the shipped policy is the only one, and levels 2 and 3 deny until a second factor exists | not applicable (dropped in M3c) | — |
| T23 | Biometric data leaking through the audit log | Audit records hold identifiers, scores and configuration digests, never templates (tested) | implemented (M3c) | The audit log is not encrypted: user ids, stations and times are personal data under the LGPD and stay on the local disk. **Removing a user does not remove them from it**: records are never rewritten, since that would break the chain, so past enrolments and decisions, and the removal itself, keep the user id, and so do that user's lockouts. Use ids that do not identify a person by themselves. |
| T24 | Unauthorized administration (enrolling, removing or unlocking a user) | Every operation is audited in its own transaction; removal asks for the user id or `--yes`, which guards against mistakes, not attackers | not covered | **There is no administrator authentication**: anyone who can open the database file can run the CLI, or edit the file directly. Enrolling also needs the key; removing and unlocking do not. Records say what was done and when, not by whom. File permissions on `data/` are the only control today. |
| T19 | Flooding the vision service | Client deadline; fail closed | partial (M2) | Availability: an attacker can keep the door shut. Accepted, since denial is the safe failure. |
| T20 | Face images leaking through the repository | Images blocked outside `docs/figures/`; only embeddings are stored | implemented (M1) | Local enrolment files under `data/` are the operator's responsibility. |

## Out of scope

- Physical attacks on the door, the cameras or the host.
- Coercion of an authorized user.
- Side channels (timing of the decision path beyond constant-time nonce comparison).

## Change log

- **M3a**: initial version; model integrity (T7), score-direction checks (T11),
  quality metrics (T12) and face-count evidence (T13).
- **M3b**: access policy; liveness denial at levels 2 and 3 (T1), 1:1 at
  level 3 and the 1:N margin (T8), lockout with backoff per (station, user)
  (T9, T10), level coherence (T11), quality gate (T12), face-count denial (T13),
  storage failures as internal errors (T21), stale evidence (T22).
- **M3c**: encrypted template vault (T14, T15), audit hash chain (T16), audit
  before grant (T17), persisted lockouts (T9), quality gate at enrolment (T12),
  no templates in the audit log (T23); the insecure development profile (T18)
  was dropped instead of built.
- **M4**: thresholds measured on LFW (T11); the quality gate and the matcher
  measured under synthetic stress (T12); open-set 1:N noted as unmeasured (T8).
- **M5**: reviewed for the end of Phase 1; mitigations linked to their
  architecture decision records.
- **Phase 4, administrative operations**: `vaultgate remove` erases a user from the
  database file, with the limits of that erasure (T14, T15, T23); `vaultgate unlock`
  clears one lockout (T9, T10); the missing administrator authentication is stated
  as a threat of its own (T24).
- **Phase 4, liveness scoring**: the core scores a head-turn challenge and ignores
  reported scores (T1, T4); failures after a challenge count towards the lockout (T9);
  level 2 now asks for a second factor, like level 3, because a screen can answer the
  challenge (T1, T11).
- **Phase 4, issuing the challenge**: the core draws, shows and audits the challenge
  when the policy asks for it, which the shipped one does not yet (T1, T4); drawing
  another by making the capture fail is not limited (T9).
- **Phase 4, unanswered challenges**: how many may be drawn without an answer is limited
  per station and claimed user (T9), with its own denial of service (T10); the vision
  service embeds a bounded number of key frames (T9).
