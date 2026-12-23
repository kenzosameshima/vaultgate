//! Issuing the head-turn liveness challenge (ADR 0013): drawing it and telling the
//! person, mirroring `vaultgate.issuing`.
//!
//! The policy decides whether an attempt is asked for one
//! ([`crate::engine::PolicyEngine::challenge_due`]). The words are those of the Python
//! reference, held equal by `proto/testdata/challenge_issue.json`.

use vaultgate_proto::v1::{HeadTurn, LivenessChallenge};

use crate::lockout::Micros;

/// What the policy wants asked; the turns themselves are drawn by [`draw`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChallengeOrder {
    /// How many head turns.
    pub turns: u32,
    /// Time to do them.
    pub max_duration_ms: u32,
    /// When the challenge is issued.
    pub issued_at: Micros,
}

/// Draws every turn from the operating system's cryptographic generator.
///
/// # Errors
/// The generator fails.
pub fn draw(order: &ChallengeOrder) -> Result<LivenessChallenge, getrandom::Error> {
    let mut coins = vec![0_u8; order.turns as usize];
    getrandom::fill(&mut coins)?;
    let side = |coin: &u8| match coin & 1 {
        0 => HeadTurn::Left as i32,
        _ => HeadTurn::Right as i32,
    };
    Ok(LivenessChallenge {
        turns: coins.iter().map(side).collect(),
        max_duration_ms: order.max_duration_ms,
    })
}

/// The languages the instructions exist in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    /// English.
    En,
    /// Portuguese.
    Pt,
}

struct Words {
    before: &'static str,
    left: &'static str,
    right: &'static str,
    /// What comes before and after the time allowed, in seconds.
    time: (&'static str, &'static str),
    decimal_mark: &'static str,
}

const ENGLISH: Words = Words {
    before: "Liveness check: face the camera.\n\
        Turn your head slowly, in this order, and face the camera again after each turn:",
    left: "to your own left",
    right: "to your own right",
    time: (
        "You have up to ",
        " s. Then keep facing the camera until the answer appears.",
    ),
    decimal_mark: ".",
};

const PORTUGUESE: Words = Words {
    before: "Verificação de vivacidade: olhe para a câmera.\n\
        Vire a cabeça devagar, nesta ordem, e volte a olhar para a câmera depois de cada giro:",
    left: "para a sua esquerda",
    right: "para a sua direita",
    time: (
        "Você tem até ",
        " s. Depois, continue olhando para a câmera até aparecer a resposta.",
    ),
    decimal_mark: ",",
};

/// What to tell the person before the capture starts.
#[must_use]
pub fn prompt(challenge: &LivenessChallenge, language: Language) -> String {
    let words = match language {
        Language::En => ENGLISH,
        Language::Pt => PORTUGUESE,
    };
    let mut lines = vec![words.before.to_owned()];
    for (n, turn) in (1..).zip(challenge.turns()) {
        let side = match turn {
            HeadTurn::Left => words.left,
            HeadTurn::Right => words.right,
            HeadTurn::Unspecified => "?", // never drawn
        };
        lines.push(format!("  {n}. {side}"));
    }
    let seconds = (f64::from(challenge.max_duration_ms) / 1000.0)
        .to_string()
        .replace('.', words.decimal_mark);
    lines.push(format!("{}{seconds}{}", words.time.0, words.time.1));
    lines.join("\n")
}
