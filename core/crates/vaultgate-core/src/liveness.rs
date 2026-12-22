//! Scoring of the head-turn liveness challenge (ADR 0013), ported from the Python
//! reference (`policy/liveness.py`), where the turn signal is derived.
//!
//! [`challenge_problem`] decides whether the trace in the evidence meets the
//! challenge the core issued. The trace is untrusted: anything missing, malformed,
//! out of order or implausible fails. The checks run in the reference's order and
//! name the failure with the same words, which the decision vectors compare.

use vaultgate_proto::v1::{
    AuthRequest, FaceLandmarks, HeadTurn, LivenessChallenge, LivenessFrame, LivenessTrace, Point,
    VisionEvidence,
};

use crate::config::{CheckStatus, LivenessPolicy};
use crate::lockout::{Micros, from_proto, seconds};
use crate::matching::Metric;

const LEFT: i32 = HeadTurn::Left as i32;
const RIGHT: i32 = HeadTurn::Right as i32;

type Vector = (f64, f64);
type Problem = &'static str;

/// The first reason the evidence does not meet the issued challenge, or `None`.
#[must_use]
pub fn challenge_problem(
    request: &AuthRequest,
    gate: &LivenessPolicy,
    clock_skew_s: f64,
) -> Option<Problem> {
    check(request, gate, seconds(clock_skew_s)).err()
}

fn check(request: &AuthRequest, gate: &LivenessPolicy, skew: Micros) -> Result<(), Problem> {
    if gate.status != CheckStatus::Calibrated {
        return Err("the liveness check is not calibrated");
    }
    let (Some(issued), Some(issued_at)) = (
        request.issued_challenge.as_ref(),
        request.challenge_issued_at.as_ref().and_then(from_proto),
    ) else {
        return Err("the issued challenge is not valid");
    };
    if issued.turns.is_empty() || !issued.turns.iter().all(|t| [LEFT, RIGHT].contains(t)) {
        return Err("the issued challenge is not valid");
    }
    let evidence = request.evidence.as_ref().ok_or("no liveness trace")?;
    let trace = evidence
        .liveness_trace
        .as_ref()
        .ok_or("no liveness trace")?;
    if trace.challenge.as_ref() != Some(issued) {
        return Err("the trace answers another challenge");
    }
    check_timing(evidence, trace, issued, issued_at, gate, skew)?;
    let faces = trace
        .frames
        .iter()
        .map(|frame| Face::read(frame, gate))
        .collect::<Result<Vec<_>, _>>()?;
    check_movement(&faces, gate)?;
    check_performance(evidence, trace, &faces, issued, gate)
}

// --- the checks, in order ---------------------------------------------------------------

fn check_timing(
    evidence: &VisionEvidence,
    trace: &LivenessTrace,
    issued: &LivenessChallenge,
    issued_at: Micros,
    gate: &LivenessPolicy,
    skew: Micros,
) -> Result<(), Problem> {
    let started_at = trace
        .started_at
        .as_ref()
        .and_then(from_proto)
        .filter(|&at| at >= issued_at - skew)
        .ok_or("the trace starts before the challenge was issued")?;
    let offsets: Vec<u32> = trace.frames.iter().map(|f| f.offset_ms).collect();
    let last = *offsets.last().ok_or("frame offsets do not increase")?;
    if offsets.windows(2).any(|pair| pair[1] <= pair[0]) {
        return Err("frame offsets do not increase");
    }
    if offsets
        .windows(2)
        .any(|pair| pair[1] - pair[0] > gate.max_frame_gap_ms)
    {
        return Err("the capture has a gap");
    }
    if last > issued.max_duration_ms.min(gate.max_duration_ms) {
        return Err("the capture took too long");
    }
    // The evidence describes the last frame, so both must have been taken together.
    let ended_at = started_at + i64::from(last) * 1000;
    if evidence
        .captured_at
        .as_ref()
        .and_then(from_proto)
        .is_none_or(|at| (at - ended_at).abs() > skew)
    {
        return Err("the trace does not end in the matched capture");
    }
    Ok(())
}

/// The usable geometry of one frame.
struct Face {
    /// Centre x, centre y, width and height of the box.
    placement: [f64; 4],
    /// Shorter side of the box.
    size: f64,
    parallax: f64,
}

impl Face {
    fn read(frame: &LivenessFrame, gate: &LivenessPolicy) -> Result<Self, Problem> {
        const NOT_ONE_FACE: Problem = "a frame does not show exactly one face with landmarks";
        let (1, Some(bbox), Some(landmarks)) = (
            frame.face_count,
            frame.bbox.as_ref(),
            frame.landmarks.as_ref(),
        ) else {
            return Err(NOT_ONE_FACE);
        };
        let axes = Axes::of(landmarks).ok_or(NOT_ONE_FACE)?;
        let [x, y, width, height] = [bbox.x, bbox.y, bbox.width, bbox.height].map(f64::from);
        // Sums of finite f32 values cannot overflow in f64, so the axes are finite
        // exactly when every landmark is.
        if ![x, y, width, height].iter().all(|v| v.is_finite()) || !axes.is_finite() {
            return Err("a measurement is not finite");
        }
        let (eyes_px, mouth_px) = (norm(axes.eyes), norm(axes.mouth));
        if width.min(height) <= 0.0
            || eyes_px.min(mouth_px) < gate.min_landmark_span_px
            // Negative when left and right are swapped, which would invert the turns.
            || cross(axes.eyes, axes.mouth) < gate.min_axis_sine * (eyes_px * mouth_px)
        {
            return Err("the face geometry is degenerate");
        }
        Ok(Self {
            placement: [x + width / 2.0, y + height / 2.0, width, height],
            size: width.min(height),
            parallax: axes.parallax(),
        })
    }
}

fn check_movement(faces: &[Face], gate: &LivenessPolicy) -> Result<(), Problem> {
    for pair in faces.windows(2) {
        let (before, after) = (&pair[0], &pair[1]);
        let limit = gate.max_movement * before.size;
        let moved = |(a, b): (&f64, &f64)| (a - b).abs() > limit;
        if after.placement.iter().zip(&before.placement).any(moved) {
            return Err("the face moved too far between frames");
        }
    }
    Ok(())
}

/// The turns and the identity of who performed them.
fn check_performance(
    evidence: &VisionEvidence,
    trace: &LivenessTrace,
    faces: &[Face],
    issued: &LivenessChallenge,
    gate: &LivenessPolicy,
) -> Result<(), Problem> {
    let (Some(first), Some(last)) = (faces.first(), faces.last()) else {
        return Err("frame offsets do not increase");
    };
    let shifts: Vec<f64> = faces.iter().map(|f| f.parallax - first.parallax).collect();
    if first.parallax.abs().max(last.parallax.abs()) > gate.max_frontal_parallax
        || (last.parallax - first.parallax).abs() > gate.max_return_shift
    {
        return Err("the capture does not start and end frontal");
    }
    let turns = turns(&shifts, gate)
        .filter(|turns| turns.iter().map(|t| t.direction).eq(issued.turns.clone()))
        .ok_or("the turns are not the ones of the challenge")?;
    if turns
        .iter()
        .any(|turn| turn.largest_step > gate.max_step_share * turn.peak)
    {
        return Err("a turn is not gradual");
    }

    let embeddings: Vec<&[f32]> = trace.frames.iter().map(|f| &f.embedding[..]).collect();
    let (Some(first), Some(&last)) = (embeddings.first(), embeddings.last()) else {
        return Err("a key frame has no embedding");
    };
    if first.is_empty() || last.is_empty() {
        return Err("a key frame has no embedding");
    }
    for turn in &turns {
        let nearest = turn.peak - gate.peak_tolerance;
        let is_key = |&n: &usize| !embeddings[n].is_empty() && shifts[n].abs() >= nearest;
        if !turn.frames.iter().any(is_key) {
            return Err("a key frame has no embedding");
        }
    }
    if last != evidence.embedding {
        return Err("the trace does not end in the matched capture");
    }
    // Every embedding in the trace, not only the required ones.
    let mut present = embeddings.iter().filter(|e| !e.is_empty());
    if !present.all(|e| same_person(e, last, gate)) {
        return Err("the key frames do not show one person");
    }
    Ok(())
}

struct Turn {
    direction: i32,
    /// Frames in which the head was turned far enough.
    frames: Vec<usize>,
    /// The furthest shift.
    peak: f64,
    /// Largest change between consecutive frames, from the last frontal frame before the
    /// turn to the first one after it.
    largest_step: f64,
}

/// The turns performed, or `None` if one follows another without a return.
///
/// The last frame must be frontal, or the steps of the last turn are not complete.
fn turns(shifts: &[f64], gate: &LivenessPolicy) -> Option<Vec<Turn>> {
    let mut done = Vec::new();
    let mut current: Option<Turn> = None;
    let mut largest_step = 0.0_f64;
    let mut previous = 0.0;
    for (n, shift) in shifts.iter().enumerate() {
        largest_step = largest_step.max((shift - previous).abs());
        previous = *shift;
        if shift.abs() <= gate.max_return_shift {
            done.extend(current.take().map(|turn| Turn {
                largest_step,
                ..turn
            }));
            largest_step = 0.0;
        } else if shift.abs() >= gate.min_turn_shift {
            let direction = if *shift > 0.0 { LEFT } else { RIGHT };
            let turn = current.get_or_insert(Turn {
                direction,
                frames: Vec::new(),
                peak: 0.0,
                largest_step: 0.0,
            });
            if turn.direction != direction {
                return None;
            }
            turn.frames.push(n);
            turn.peak = turn.peak.max(shift.abs());
        }
    }
    done.extend(current);
    Some(done)
}

/// Unusable embeddings (other length, zero or non-finite) are never the same person.
fn same_person(embedding: &[f32], last: &[f32], gate: &LivenessPolicy) -> bool {
    Metric::CosineSimilarity
        .compare(embedding, last)
        .is_some_and(|score| score >= gate.min_key_frame_similarity)
}

// --- helpers ----------------------------------------------------------------------------

struct Axes {
    /// Right eye to left eye.
    eyes: Vector,
    /// Midpoint of the eyes to midpoint of the mouth.
    mouth: Vector,
    /// Midpoint of the eyes to the nose.
    nose: Vector,
}

impl Axes {
    fn of(landmarks: &FaceLandmarks) -> Option<Self> {
        let right_eye = xy(landmarks.right_eye?);
        let left_eye = xy(landmarks.left_eye?);
        let nose = xy(landmarks.nose?);
        let right_mouth = xy(landmarks.right_mouth?);
        let left_mouth = xy(landmarks.left_mouth?);
        let eye_mid = mid(right_eye, left_eye);
        Some(Self {
            eyes: minus(left_eye, right_eye),
            mouth: minus(mid(right_mouth, left_mouth), eye_mid),
            nose: minus(nose, eye_mid),
        })
    }

    fn is_finite(&self) -> bool {
        [self.eyes, self.mouth, self.nose]
            .iter()
            .all(|v| v.0.is_finite() && v.1.is_finite())
    }

    /// Position of the nose along the eye line, in eye distances: positive towards the
    /// subject's own left eye.
    ///
    /// It is `a` in `nose = a * eyes + b * mouth`. It hardly changes when a flat picture
    /// is tilted, and grows when a head turns to the subject's left, because the nose
    /// sticks out of the plane of the other points.
    fn parallax(&self) -> f64 {
        cross(self.nose, self.mouth) / cross(self.eyes, self.mouth)
    }
}

fn xy(point: Point) -> Vector {
    (f64::from(point.x), f64::from(point.y))
}

fn mid(a: Vector, b: Vector) -> Vector {
    (f64::midpoint(a.0, b.0), f64::midpoint(a.1, b.1))
}

fn minus(a: Vector, b: Vector) -> Vector {
    (a.0 - b.0, a.1 - b.1)
}

fn cross(a: Vector, b: Vector) -> f64 {
    a.0 * b.1 - a.1 * b.0
}

fn norm(a: Vector) -> f64 {
    (a.0 * a.0 + a.1 * a.1).sqrt()
}
