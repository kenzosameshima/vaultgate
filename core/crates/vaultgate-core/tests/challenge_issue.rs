//! Issuing the liveness challenge: the cases shared with the Python reference
//! (`proto/testdata/challenge_issue.json`), and attempts that are asked for one.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests fail on unexpected errors"
)]

mod common;

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::Path;

use common::{KEY, engine, face, technique, vector_request};
use rusqlite::Connection;
use serde_json::{Value, json};
use vaultgate_core::access::{AccessController, Capture, load_lockouts};
use vaultgate_core::config::{Level, PolicyConfig, ThresholdsConfig};
use vaultgate_core::engine::{PolicyEngine, Reason};
use vaultgate_core::issuing::{ChallengeOrder, Language, draw, prompt};
use vaultgate_core::lockout::{LockoutEntry, LockoutKey, Lockouts, Micros, from_iso, to_iso};
use vaultgate_core::store::{connect, prepare, verify_audit};
use vaultgate_proto::v1::{
    AuthRequest, DecisionReason, HeadTurn, LivenessChallenge, VisionEvidence,
};

const CASES: &str = include_str!("../../../../proto/testdata/challenge_issue.json");
const NOW: Micros = 1_800_000_000_000_000;
const SECOND: Micros = 1_000_000;

fn text(value: &Value) -> String {
    value.as_str().unwrap().to_owned()
}

fn lockouts(locked: &Value) -> Lockouts {
    let entries = locked.as_array().unwrap().iter().map(|row| {
        let key = LockoutKey {
            station_id: text(&row["station_id"]),
            user_id: text(&row["user_id"]),
        };
        let entry = LockoutEntry {
            strikes: 1,
            locked_until: from_iso(row["until"].as_str().unwrap()),
            ..LockoutEntry::default()
        };
        (key, entry)
    });
    Lockouts {
        entries: entries.collect(),
    }
}

#[test]
fn a_challenge_is_issued_in_the_same_cases_as_in_python() {
    let document: Value = serde_json::from_str(CASES).unwrap();
    let thresholds: ThresholdsConfig =
        serde_json::from_value(document["thresholds"].clone()).unwrap();
    let engines: BTreeMap<String, PolicyEngine> = document["policies"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(name, policy)| {
            let policy: PolicyConfig = serde_json::from_value(policy.clone()).unwrap();
            let engine = PolicyEngine::new(policy, thresholds.clone()).unwrap();
            (name.clone(), engine)
        })
        .collect();
    let now = from_iso(document["now"].as_str().unwrap()).unwrap();
    let mut issued = 0;
    for case in document["cases"].as_array().unwrap() {
        let request = AuthRequest {
            station_id: text(&case["station"]),
            requested_level: i32::try_from(case["level"].as_i64().unwrap()).unwrap(),
            claimed_user_id: case["claim"].as_str().map(str::to_owned),
            ..AuthRequest::default()
        };
        let engine = &engines[case["policy"].as_str().unwrap()];
        let due = engine.challenge_due(&request, &lockouts(&case["locked"]), now);
        let order = due.unwrap().map(|(order, _)| order);
        let found = order.as_ref().map_or(
            Value::Null,
            |order| json!({"turns": order.turns, "max_duration_ms": order.max_duration_ms}),
        );
        assert_eq!(found, case["issued"], "{}", case["name"]);
        assert!(order.is_none_or(|order| order.issued_at == now));
        issued += usize::from(!found.is_null());
    }
    assert!(issued >= 5, "only {issued} cases issue a challenge");
}

#[test]
fn challenges_left_unanswered_are_limited_as_in_python() {
    let document: Value = serde_json::from_str(CASES).unwrap();
    let policy = serde_json::from_value(document["policies"]["calibrated"].clone()).unwrap();
    let thresholds = serde_json::from_value(document["thresholds"].clone()).unwrap();
    let engine = PolicyEngine::new(policy, thresholds).unwrap();
    let start = from_iso(document["now"].as_str().unwrap()).unwrap();
    let after = |seconds: &Value| seconds.as_i64().map(|s| start + s * SECOND);
    let sequences = document["sequences"].as_array().unwrap();
    assert!(sequences.len() >= 7);
    for sequence in sequences {
        let mut state = Lockouts::default();
        for step in sequence["steps"].as_array().unwrap() {
            let now = after(&step["at"]).unwrap();
            let mut request = AuthRequest {
                station_id: text(&step["station"]),
                requested_level: i32::try_from(step["level"].as_i64().unwrap()).unwrap(),
                claimed_user_id: step["claim"].as_str().map(str::to_owned),
                ..AuthRequest::default()
            };
            if step["do"] == "end" {
                request.issued_challenge = Some(LivenessChallenge {
                    turns: vec![1, 2],
                    max_duration_ms: 6000,
                });
                request.challenge_issued_at = after(&step["asked_at"]).map(stamp);
                let reason = reason_of(&step["reason"]);
                state = engine.refuse(&request, &state, reason, "", now).1;
            } else {
                let (issued, refused) = match engine.challenge_due(&request, &state, now) {
                    Ok(Some((order, next))) => {
                        assert_eq!(order.issued_at, now);
                        state = next;
                        (true, None)
                    }
                    Ok(None) => (false, None),
                    Err(too_many) => (false, Some(too_many)),
                };
                assert_eq!(json!(issued), step["issued"], "{step}");
                assert_eq!(json!(refused), step["refused"], "{step}");
            }
            let key = LockoutKey {
                station_id: request.station_id,
                user_id: request.claimed_user_id.unwrap_or_else(|| "*".into()),
            };
            let entry = state.entries.get(&key).cloned().unwrap_or_default();
            let unanswered: Vec<Micros> = step["unanswered"]
                .as_array()
                .unwrap()
                .iter()
                .map(|at| after(at).unwrap())
                .collect();
            assert_eq!(entry.unanswered, unanswered, "{step}");
            assert_eq!(json!(entry.failures.len()), step["failures"], "{step}");
            assert_eq!(entry.locked_until, after(&step["locked_until"]), "{step}");
            // Nothing left to remember, nothing kept.
            let kept = state
                .entries
                .values()
                .all(|e| *e != LockoutEntry::default());
            assert!(kept, "{step}");
        }
    }
}

#[test]
fn a_lowered_limit_waits_until_enough_challenges_expire() {
    let document: Value = serde_json::from_str(CASES).unwrap();
    let policy: PolicyConfig =
        serde_json::from_value(document["policies"]["calibrated"].clone()).unwrap();
    assert_eq!(policy.lockout.max_unanswered_challenges, 2);
    let key = LockoutKey {
        station_id: "door-1".into(),
        user_id: "minister".into(),
    };
    let state = [0, 10, 20].iter().fold(Lockouts::default(), |state, at| {
        state.record_challenge(&key, NOW + at * SECOND, &policy.lockout)
    });
    let resumes = state.issuing_resumes(&key, NOW + 30 * SECOND, &policy.lockout);
    assert_eq!(resumes, Some(NOW + 310 * SECOND));
}

fn reason_of(value: &Value) -> Reason {
    let all = [
        Reason::NoFace,
        Reason::LivenessFailed,
        Reason::NoMatch,
        Reason::StaleEvidence,
        Reason::VisionUnavailable,
        Reason::InternalError,
        Reason::UnsupportedModel,
    ];
    let known = |reason: &Reason| json!(*reason as i32) == *value;
    all.into_iter().find(known).unwrap()
}

#[test]
fn the_prompt_has_the_words_of_the_python_one() {
    let document: Value = serde_json::from_str(CASES).unwrap();
    let prompts = document["prompts"].as_array().unwrap();
    assert!(prompts.len() >= 4);
    for case in prompts {
        let language = match case["language"].as_str().unwrap() {
            "en" => Language::En,
            "pt" => Language::Pt,
            other => panic!("unknown language {other}"),
        };
        let challenge = LivenessChallenge {
            turns: serde_json::from_value(case["turns"].clone()).unwrap(),
            max_duration_ms: serde_json::from_value(case["max_duration_ms"].clone()).unwrap(),
        };
        assert_eq!(prompt(&challenge, language), case["text"].as_str().unwrap());
    }
}

#[test]
fn every_turn_is_drawn_and_no_sequence_is_favoured() {
    let order = ChallengeOrder {
        turns: 3,
        max_duration_ms: 8000,
        issued_at: NOW,
    };
    let mut counts: BTreeMap<Vec<i32>, i32> = BTreeMap::new();
    for _ in 0..4000 {
        let challenge = draw(&order).unwrap();
        assert_eq!(challenge.max_duration_ms, 8000);
        assert!(challenge.turns.iter().all(|t| *t == 1 || *t == 2));
        *counts.entry(challenge.turns).or_default() += 1;
    }
    assert_eq!(counts.len(), 8);
    // 500 expected each, standard deviation 21.
    assert!(counts.values().all(|n| (n - 500).abs() < 126), "{counts:?}");
}

/// A camera, a person and a clock that moves on while they do what they are asked.
struct Door {
    now: Cell<Micros>,
    asked: RefCell<Vec<Option<LivenessChallenge>>>,
}

impl Door {
    fn new() -> Self {
        Self {
            now: Cell::new(NOW),
            asked: RefCell::default(),
        }
    }

    /// The minister performs `turns` and the service says it answers `asked`.
    ///
    /// The frames come from a decision vector: two frontal frames, six out and back to
    /// the left, six to the right, one frontal.
    fn film(&self, turns: &[i32], asked: Option<&LivenessChallenge>) -> VisionEvidence {
        self.asked.borrow_mut().push(asked.cloned());
        let (request, _) = vector_request("level-3-verified");
        let mut evidence = request.evidence.unwrap();
        let mut trace = evidence.liveness_trace.take().unwrap();
        assert_eq!(trace.frames.len(), 15);
        let mut frames = trace.frames[..2].to_vec();
        for turn in turns {
            let from = if *turn == HeadTurn::Left as i32 { 2 } else { 8 };
            frames.extend_from_slice(&trace.frames[from..from + 6]);
        }
        frames.push(trace.frames[14].clone());
        for (n, frame) in (0_u32..).zip(&mut frames) {
            frame.offset_ms = n * 100;
        }
        let length = i64::from(frames.last().unwrap().offset_ms) * 1000;
        let started = self.now.get() + SECOND;
        self.now.set(started + length + SECOND);
        trace.frames = frames;
        trace.challenge = asked.cloned();
        trace.started_at = Some(stamp(started));
        evidence.captured_at = Some(stamp(started + length));
        evidence.liveness_trace = Some(trace);
        evidence
    }
}

fn stamp(at: Micros) -> prost_types::Timestamp {
    prost_types::Timestamp {
        seconds: at.div_euclid(SECOND),
        nanos: i32::try_from(at.rem_euclid(SECOND) * 1000).unwrap(),
    }
}

fn controller() -> AccessController {
    let db = Connection::open_in_memory().unwrap();
    prepare(&db).unwrap();
    let mut access = AccessController::new(db, engine(), KEY);
    let faces = [face("minister")];
    access
        .enrol("minister", Level::Minister, &technique(), &faces, NOW)
        .unwrap();
    access
}

fn attempt_at(level: Level) -> AuthRequest {
    AuthRequest {
        request_id: "req-1".into(),
        station_id: "door-1".into(),
        requested_level: level as i32,
        claimed_user_id: Some("minister".into()),
        ..AuthRequest::default()
    }
}

fn events(access: &AccessController) -> Vec<Value> {
    let mut statement = access
        .db()
        .prepare("SELECT record FROM audit ORDER BY seq")
        .unwrap();
    let rows = statement
        .query_map([], |row| row.get::<_, String>(0))
        .unwrap();
    rows.map(|row| serde_json::from_str::<Value>(&row.unwrap()).unwrap()["event"].clone())
        .collect()
}

fn kinds(access: &AccessController) -> Vec<String> {
    events(access).iter().map(|e| text(&e["kind"])).collect()
}

fn evidence(evidence: VisionEvidence) -> Capture {
    Capture::Evidence(Box::new(evidence))
}

#[test]
fn the_challenge_sent_is_the_one_scored_and_audited() {
    let (door, mut access) = (Door::new(), controller());
    let decision = access.attempt(
        attempt_at(Level::Minister),
        |_, asked| evidence(door.film(&asked.unwrap().turns, asked)),
        || door.now.get(),
    );
    assert_eq!(decision.reason(), DecisionReason::Granted);
    assert_eq!(decision.audit_id, "3");

    let asked = door.asked.borrow()[0].clone().unwrap();
    let names: Vec<&str> = asked
        .turns
        .iter()
        .map(|&t| if t == 1 { "LEFT" } else { "RIGHT" })
        .collect();
    assert_eq!(
        events(&access)[1],
        json!({
            "kind": "challenge",
            "request_id": "req-1",
            "station_id": "door-1",
            "requested_level": 3,
            "claimed_user_id": "minister",
            "turns": names,
            "max_duration_ms": 6000,
            "issued_at": to_iso(NOW),
            "policy_version": "policy p.1; thresholds t.1",
        })
    );
    assert!(verify_audit(access.db()).unwrap().broken_at.is_none());
}

#[test]
fn a_challenge_in_the_callers_request_is_ignored() {
    let (door, mut access) = (Door::new(), controller());
    let mut request = attempt_at(Level::General);
    request.issued_challenge = Some(LivenessChallenge {
        turns: vec![1],
        max_duration_ms: 1,
    });
    request.challenge_issued_at = Some(stamp(NOW));
    let decision = access.attempt(
        request,
        |_, asked| evidence(door.film(&[], asked)),
        || door.now.get(),
    );
    assert_eq!(decision.reason(), DecisionReason::Granted); // level 1 asks for nothing
    assert_eq!(*door.asked.borrow(), [None]);
    assert_eq!(kinds(&access), ["enrolment", "decision"]);
}

#[test]
fn failing_the_challenge_locks_and_a_locked_person_is_not_asked() {
    let (door, mut access) = (Door::new(), controller());
    let reasons: Vec<DecisionReason> = (0..4)
        .map(|_| {
            let other_way = |asked: Option<&LivenessChallenge>| -> Vec<i32> {
                asked.map_or_else(Vec::new, |c| c.turns.iter().map(|t| 3 - t).collect())
            };
            let decision = access.attempt(
                attempt_at(Level::Minister),
                |_, asked| evidence(door.film(&other_way(asked), asked)),
                || door.now.get(),
            );
            decision.reason()
        })
        .collect();
    assert_eq!(reasons[..3], [DecisionReason::LivenessFailed; 3]);
    assert_eq!(reasons[3], DecisionReason::LockedOut);
    let asked: Vec<bool> = door.asked.borrow().iter().map(Option::is_some).collect();
    assert_eq!(asked, [true, true, true, false]);
}

#[test]
fn the_service_cannot_choose_the_challenge() {
    let (door, mut access) = (Door::new(), controller());
    let decision = access.attempt(
        attempt_at(Level::Minister),
        |_, asked| {
            let mut own = asked.unwrap().clone();
            own.turns.push(HeadTurn::Left as i32);
            evidence(door.film(&own.turns.clone(), Some(&own)))
        },
        || door.now.get(),
    );
    assert_eq!(decision.reason(), DecisionReason::LivenessFailed);
}

#[test]
fn an_answer_filmed_before_the_challenge_was_issued_is_refused() {
    let (door, mut access) = (Door::new(), controller());
    let decision = access.attempt(
        attempt_at(Level::Minister),
        |_, asked| {
            door.now.set(NOW - 5 * SECOND); // the film ends about two seconds before NOW
            let film = door.film(&asked.unwrap().turns, asked);
            door.now.set(NOW);
            evidence(film)
        },
        || door.now.get(),
    );
    assert_eq!(decision.reason(), DecisionReason::LivenessFailed);
    assert_eq!(
        events(&access)[2]["detail"],
        "the trace starts before the challenge was issued"
    );
}

#[test]
fn an_unavailable_service_does_not_count_but_leaves_the_challenge_in_the_audit() {
    let (door, mut access) = (Door::new(), controller());
    let gone = |_: &str, _: Option<&LivenessChallenge>| Capture::Unavailable("timeout".into());
    let decision = access.attempt(attempt_at(Level::Minister), gone, || door.now.get());
    assert_eq!(decision.reason(), DecisionReason::VisionUnavailable);
    assert_eq!(kinds(&access), ["enrolment", "challenge", "decision"]);
    assert_eq!(unanswered(access.db()), 1);
    // The next attempt is asked again, and a grant clears what is recorded.
    let decision = access.attempt(
        attempt_at(Level::Minister),
        |_, asked| evidence(door.film(&asked.unwrap().turns, asked)),
        || door.now.get(),
    );
    assert!(decision.granted);
    assert!(load_lockouts(access.db()).unwrap().entries.is_empty());
}

/// Challenges without an answer, of every key together.
fn unanswered(db: &Connection) -> usize {
    let entries = load_lockouts(db).unwrap().entries;
    entries.values().map(|entry| entry.unanswered.len()).sum()
}

#[test]
fn challenges_given_up_are_limited_until_they_expire() {
    type End = fn() -> Capture;
    let ends: [End; 2] = [
        || Capture::Unavailable("timeout".into()),
        || Capture::Failed("no camera".into()),
    ];
    for end in ends {
        let (door, mut access) = (Door::new(), controller());
        for _ in 0..2 {
            let _ = access.attempt(attempt_at(Level::Minister), |_, _| end(), || door.now.get());
        }
        let decision = access.attempt(
            attempt_at(Level::Minister),
            |_, _| panic!("neither asked nor filmed"),
            || door.now.get(),
        );
        assert_eq!(decision.reason(), DecisionReason::LockedOut);
        let until = to_iso(NOW + 300 * SECOND);
        assert_eq!(
            events(&access).last().unwrap()["detail"],
            format!("2 challenges unanswered by minister at door-1; the next one at {until}")
        );
        door.now.set(NOW + 300 * SECOND);
        let decision = access.attempt(
            attempt_at(Level::Minister),
            |_, asked| evidence(door.film(&asked.unwrap().turns, asked)),
            || door.now.get(),
        );
        assert!(decision.granted);
    }
}

/// Each attempt has a connection of its own and starts while the one before is asked.
#[test]
fn attempts_at_the_same_time_share_the_limit() {
    let path = std::env::temp_dir().join(format!("vaultgate-crowd-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut first = AccessController::new(connect(&path).unwrap(), engine(), KEY);
    let faces = [face("minister")];
    first
        .enrol("minister", Level::Minister, &technique(), &faces, NOW)
        .unwrap();
    let (door, reasons) = (Door::new(), RefCell::new(Vec::new()));
    crowd(&path, &door, &reasons);
    let (granted, locked) = (DecisionReason::Granted, DecisionReason::LockedOut);
    assert_eq!(*reasons.borrow(), [locked, granted, granted]);
    assert_eq!(
        kinds(&first).iter().filter(|k| *k == "challenge").count(),
        2
    );
    drop(first);
    std::fs::remove_file(&path).unwrap();
}

fn crowd(path: &Path, door: &Door, reasons: &RefCell<Vec<DecisionReason>>) {
    let mut access = AccessController::new(connect(path).unwrap(), engine(), KEY);
    let decision = access.attempt(
        attempt_at(Level::Minister),
        |_, asked| {
            crowd(path, door, reasons);
            evidence(door.film(&asked.unwrap().turns, asked))
        },
        || door.now.get(),
    );
    reasons.borrow_mut().push(decision.reason());
}

#[test]
fn a_challenge_that_cannot_be_audited_is_not_shown() {
    let mut access = controller();
    access
        .db()
        .execute_batch(
            "CREATE TRIGGER audit_full BEFORE INSERT ON audit \
             BEGIN SELECT RAISE(ABORT, 'disk full'); END;",
        )
        .unwrap();
    let decision = access.attempt(
        attempt_at(Level::Minister),
        |_, _| panic!("the capture must not start"),
        || NOW,
    );
    assert_eq!(decision.reason(), DecisionReason::InternalError);
}
