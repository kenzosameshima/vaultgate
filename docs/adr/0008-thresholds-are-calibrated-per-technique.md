# Thresholds are calibrated per technique and never assumed

A threshold belongs to a technique, an embedding model measured behind a given
detector, and to a named operating point; access levels refer to operating
points by name. Each technique states its metric, the metric's direction and
its calibration status. Measured points are derived from impostor scores for a
target false accept rate, only when the sample holds at least 3 / target
impostor pairs (rule of three), and report the Wilson upper bound with the
measured rate. Uncalibrated techniques cannot grant access.

**Why.** Detection and alignment change score distributions, so a threshold
published for a model does not transfer to another detector. A similarity read
as a distance, or a threshold loosened by a typo, silently turns into false
accepts; declared directions and the level-coherence check make both load
errors.

**Consequences.** LFW's 3000 impostor pairs cannot support targets below 1e-3,
so stricter points for higher levels wait for a larger evaluation set instead
of being extrapolated.
