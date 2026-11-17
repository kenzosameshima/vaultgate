# Level 3 is 1:1 verification against a claimed identity

The minister's level never searches the gallery: the person claims an identity
(badge or ID) and the probe is compared with that identity's templates only. A
claim at levels 1 and 2 also switches to 1:1; unclaimed attempts there use 1:N
identification, accepted only when the best match beats the second by the
level's minimum margin.

**Why.** In 1:N the chance that some enrolled person matches an impostor grows
with the gallery size, so the false accept rate of the highest level would
depend on how many people are enrolled at the lowest. 1:1 keeps it at the
calibrated operating point. A claim of an unknown user is denied as `NO_MATCH`,
like a wrong face, so claims cannot enumerate users.

**Considered options.** 1:N everywhere with a stricter threshold at level 3 is
more convenient, but its error rate cannot be bounded without knowing the
gallery. 1:N followed by a confirmation step adds friction without fixing that.
