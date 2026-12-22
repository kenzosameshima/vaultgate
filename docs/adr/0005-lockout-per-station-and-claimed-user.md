# Lockout is keyed by station and claimed user

Repeated counted failures lock the pair (station, claimed user) with
exponential backoff, not the user everywhere and not the station for everyone.
Unclaimed 1:N attempts share one anonymous key per station with a higher limit.
Capture problems (no face, low quality) do not count.

**Why.** Locking the user globally lets anyone at any door lock the minister
out by failing on purpose with the minister's identity. Locking the station
stops everyone there because of one person. Keying by both limits brute force
at a door while bounding the denial of service to one person at one door for
the backoff window (T9, T10 in the threat model).

**Consequences.** The state is persisted and updated in the same transaction as
the audit record, so it holds across processes. `vaultgate unlock` clears one key
at a time, audited; there is no way to clear them all. Lockouts belong to the
claimed id, not to the enrolment: removing a user keeps them, so removal and
re-enrolment cannot reset one.
