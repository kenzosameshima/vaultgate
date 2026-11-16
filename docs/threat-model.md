# Threat model

A living document: every pull request that changes a trust boundary, a
mitigation or a known limit updates it. Status values say what exists in the
code **today**, never what is planned.

- **implemented**: in the code and covered by tests.
- **planned (Mx)**: designed, scheduled for the named milestone.
- **not covered**: known gap with no mitigation in scope yet.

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
| T1  | Presentation attack (photo, screen, mask) | Liveness evidence; levels 2 and 3 deny when liveness is not established | not covered (stub reports `NONE`); planned (M3b policy denies, Phase 4 blink and active challenge) | Until Phase 4, a printed photo can pass level 1 if the level-1 policy does not require liveness. |
| T2  | Frame injection through a virtual camera (OBS, v4l2loopback) or a replaced device | Planned: device allow-list, active challenge bound to the request nonce | not covered | Software cannot prove a frame came from a physical sensor; hardware attestation is out of scope. |
| T3  | Replay of stale or recorded evidence over the wire | 32-byte nonce per request, echoed and compared in constant time; station must match | implemented (M2) | See T4. |
| T4  | Compromised vision process fabricates evidence | Process boundary; the core validates fields; the nonce only proves freshness of the *call*, not honesty of the *service* | not covered | **The nonce does not protect against a compromised vision process**: it can echo any nonce with fabricated evidence. Requires OS isolation and least privilege (Phase 5). |
| T5  | Rogue local process calls the vision service or the core | Loopback-only listeners, literal IPs only | implemented (M2), partial | Plaintext loopback: any local user can call `Acquire`. Future: Unix sockets with file permissions or mTLS. |
| T6  | Another process binds the same port (hijack) | `SO_REUSEPORT` disabled; a taken port is a startup error | implemented (M2) | — |
| T7  | Tampered or swapped model weights | SHA-256 pinned in `config/models.yaml`, checked on download and again on every load | implemented (M3a) | Pins are taken from the upstream Git LFS pointers; an upstream compromise before pinning is not detected. |
| T8  | False accepts growing with gallery size in 1:N | Level 3 is 1:1 against a claimed identity; per-level thresholds; top-1/top-2 margin | planned (M3b) | Levels 1 and 2 still use 1:N. |
| T9  | Brute-force attempts at a station | Lockout after N failures with exponential backoff | planned (M3b) | — |
| T10 | Lockout used as denial of service against a legitimate user | Lockout keyed by **(station, claimed user)**, not by user alone; backoff capped; administrative unlock | planned (M3b) | An attacker at one station can still lock that user out **at that station** for the backoff window. |
| T11 | Misconfigured or incoherent thresholds | Score direction declared by every matcher and every threshold; mismatches refused; thresholds validated as monotonic across levels | partial: direction checks implemented (M3a); level coherence planned (M3b) | A coherent but too permissive threshold is still possible; thresholds are versioned and audited. |
| T12 | Low-quality capture causes wrong matches | Quality metrics (sharpness, brightness, contrast, size, pose) on every face | metrics implemented (M3a); gate planned (M3b) | — |
| T13 | Several faces in the frame (tailgating, coercion) | `face_count != 1` yields no embedding and is denied | evidence implemented (M3a); denial planned (M3b) | Physical tailgating after the door opens is out of scope. |
| T14 | Template theft from disk | AES-256-GCM per record, unique nonce, `user_id` as associated data, key version field | planned (M3c) | **The key in `data/keys/` lives on the same disk as the ciphertext**: a full-disk reader gets both. OS keyring or DPAPI is future work. |
| T15 | Template swap between users | `user_id` bound as AEAD associated data | planned (M3c) | — |
| T16 | Audit log tampering | Hash chain over canonical serialization; `audit verify` reports the first broken record | planned (M3c) | **The chain detects edits but not truncation of the tail or a full rewrite** by someone who can write the file and recompute hashes. Future: signed checkpoints or external anchoring. |
| T17 | Grant without an audit record | The record is written before a grant is returned; a failed write denies | planned (M3c) | — |
| T18 | Insecure development profile left enabled | Explicit flag, visible warning, every audit record marked insecure | planned (M3c) | — |
| T19 | Flooding the vision service | Client deadline; fail closed | partial (M2) | Availability: an attacker can keep the door shut. Accepted, since denial is the safe failure. |
| T20 | Face images leaking through the repository | Images blocked outside `docs/figures/`; only embeddings are stored | implemented (M1) | Local enrolment files under `data/` are the operator's responsibility. |

## Out of scope

- Physical attacks on the door, the cameras or the host.
- Coercion of an authorized user.
- Side channels (timing of the decision path beyond constant-time nonce comparison).

## Change log

- **M3a**: initial version; model integrity (T7), score-direction checks (T11),
  quality metrics (T12) and face-count evidence (T13).
