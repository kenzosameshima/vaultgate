# A hash-chained audit record is committed before every answer

Every decision and every enrolment appends a canonical-JSON record carrying the
SHA-256 of its predecessor, in the same SQLite database. An access attempt
reads the lockout state, decides, and writes its audit record and the new
lockout state in one `BEGIN IMMEDIATE` transaction; if that transaction cannot
commit, the attempt is denied. `vaultgate audit verify` reports the first
edited, missing or reordered record.

**Why.** "Who entered, when, under which configuration" must be answerable
after the fact, and a grant that left no trace is worse than a denial. The
immediate transaction also serializes concurrent attempts, so lockout counts
cannot be lost.

**Consequences.** The chain proves edits, not completeness: someone who can
write the database can drop the newest records or rewrite the whole chain (T16).
Signed checkpoints or an external anchor would close that and are future work.
A denial that cannot be written is only logged. Removing a user and lifting a
lockout append their own records (`removal`, `unlock`) in the same transaction as
the change. Records are never rewritten, so a removed user's id stays in the
chain (T23).
