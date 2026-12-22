# Liveness is a head-turn challenge, issued and scored by the core

When a level requires liveness, the core draws a random sequence of left and
right head turns, shows it to the subject and sends it with the request nonce.
The vision service records a short sequence and returns measurements: the
landmarks of every frame and the embeddings of the key frames
(`LivenessTrace`). The core decides whether the challenge was met. It checks
the echoed challenge, the order and timing of the turns, that exactly one face
was present throughout, that every key frame shows the same person, that the
nose moved relative to the eyes and mouth as it does on a head and not on a flat
picture, and that it moved gradually: a turn is refused when most of its way out
or back happens between two consecutive frames. The embedding compared with the
vault comes from the last frame, where the subject faces the camera again.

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
a further requirement. Limiting the speed of a turn instead of its largest step
would not refuse people who turn fast, but at a low frame rate it would also let
a hard cut through. A streaming RPC would allow live feedback to the subject
but adds state on both sides.

**Consequences.** The check starts uncalibrated and denies, like an uncalibrated
technique (ADR 0008), until it is measured on consented captures and physical
attacks. After that level 1 will require it, because it stops prints, the
cheapest attack.

It opens no higher level, not even once calibrated. It raises the cost of a print,
not of a screen. Asking for gradual turns stops a hard cut between photos of the
victim facing each way, but not a video of the victim scrubbed back and forth by
hand: it moves gradually, in whatever order the challenge asks, and so needs
neither a guess nor a recording of the right sequence. Photos taken at a few more
angles can pass as well. Levels 2 and 3 therefore stay closed until there is a
second factor, or a screen detection tested against real attacks. A bent print, a
mask, an interactive deepfake and a compromised vision process are not stopped
either.

A gradual turn needs frames to be seen in. When someone turns faster than the
capture can follow, an honest turn looks like a cut and is refused, so the frame
rate of the door and the prompt to turn slowly become part of the check. The limit
is unmeasured, like the others.

Attempts take seconds instead of one frame. Failing after a challenge was issued
must count towards the lockout, or it could be retried freely. People who cannot
turn their head need another way in, which does not exist yet.
