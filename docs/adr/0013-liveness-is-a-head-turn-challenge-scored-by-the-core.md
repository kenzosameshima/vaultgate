# Liveness is a head-turn challenge, issued and scored by the core

When a level requires liveness, the core draws a random sequence of left and
right head turns, shows it to the subject and sends it with the request nonce.
The vision service records a short sequence and returns measurements: the
landmarks of every frame and the embeddings of the key frames
(`LivenessTrace`). The core decides whether the challenge was met. It checks
the echoed challenge, the order and timing of the turns, that exactly one face
was present throughout, that every key frame shows the same person, and that
the nose moved relative to the eyes and mouth as it does on a head and not on a
flat picture. The embedding compared with the vault comes from the last frame,
where the subject faces the camera again.

**Why.** Evidence is untrusted (ADR 0002), so a score the vision service gives
itself cannot open a door; scoring in the core keeps the rule in the two
implementations that already share decision vectors (ADR 0010). The five
landmarks come from the detector already in use, so no model is added. The head
pose used by the quality gate is not enough: tilting a flat print also changes
it. The key frames are compared because otherwise someone could show a photo of
the victim and then turn their own head.

**Considered options.** Blink detection needs eyelid contours, which YuNet does
not give, and a video passes it. A passive anti-spoofing model needs no
cooperation, but the ones found state no training data or restrict its use, and
there is no attack dataset here to evaluate them with; one may be added later as
a further requirement. A streaming RPC would allow live feedback to the subject
but adds state on both sides.

**Consequences.** The check starts uncalibrated and denies, like an uncalibrated
technique (ADR 0008), until it is measured on consented captures and physical
attacks. After that it may open level 2 and will be required at level 1; level 3
stays closed until a second factor exists. It raises the cost of a print, not of a
screen: photos of the victim facing each way, switched by hand, answer any
challenge, and so does a video that shows the right turns. A bent print, a mask,
an interactive deepfake and a compromised vision process are not stopped either.
Attempts take seconds instead of one frame. Failing after a challenge was issued
must count towards the lockout, or it could be retried freely. People who cannot
turn their head need another way in, which does not exist yet.
