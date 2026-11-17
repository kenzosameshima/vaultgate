# The access policy is a pure, fail-closed function

`PolicyEngine.decide(request, gallery, lockouts)` returns a decision and the new
lockout state and does nothing else: no I/O, an injected clock, lockouts as an
immutable value in and out. Requests pass an ordered list of gates; every gate
that is not positively passed denies with an explicit reason, and any exception
becomes an `INTERNAL_ERROR` denial that leaves the lockout state unchanged.
Persistence and auditing live outside, in the access controller.

**Why.** A pure function can be table-tested, property-tested (no grant above
clearance, every injected fault denies, determinism) and replayed from shared
vectors against the Rust core, which a stateful service cannot. Fail-closed by
construction means a new failure mode is a denial until someone proves
otherwise.

**Consequences.** Failures the caller finds before the policy runs (vision
service unreachable, nonce not echoed) still go through the engine
(`refuse`), so they produce the same decision record and count towards a
lockout like any other failure.
