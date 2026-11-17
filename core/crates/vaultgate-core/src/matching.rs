//! Scores, thresholds and matchers (phase 5), mirroring `classification.py`.
//!
//! Every score carries its metric and every metric its direction, so a
//! distance is never compared with a similarity threshold. Embeddings arrive
//! as `f32` and are compared in `f64`. Non-finite scores never win and are
//! never accepted.

use serde::{Deserialize, Serialize};

/// Which way a metric improves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    /// Similarities.
    HigherIsMoreSimilar,
    /// Distances.
    LowerIsMoreSimilar,
}

/// Supported comparison metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    /// Cosine of the angle, in [-1, 1].
    CosineSimilarity,
    /// Symmetric chi-square distance between histograms.
    ChiSquareDistance,
    /// L2 distance.
    EuclideanDistance,
}

impl Metric {
    /// The direction in which the metric means more similar.
    #[must_use]
    pub fn direction(self) -> Direction {
        match self {
            Metric::CosineSimilarity => Direction::HigherIsMoreSimilar,
            Metric::ChiSquareDistance | Metric::EuclideanDistance => Direction::LowerIsMoreSimilar,
        }
    }

    /// Inclusive range of meaningful scores and thresholds.
    #[must_use]
    pub fn valid_range(self) -> (f64, f64) {
        match self {
            Metric::CosineSimilarity => (-1.0, 1.0),
            Metric::ChiSquareDistance | Metric::EuclideanDistance => (0.0, f64::INFINITY),
        }
    }

    /// The configuration name of the metric.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Metric::CosineSimilarity => "cosine_similarity",
            Metric::ChiSquareDistance => "chi_square_distance",
            Metric::EuclideanDistance => "euclidean_distance",
        }
    }

    /// Compares two embeddings; `None` when their lengths differ.
    #[must_use]
    pub fn compare(self, probe: &[f32], reference: &[f32]) -> Option<f64> {
        if probe.len() != reference.len() {
            return None;
        }
        let pairs = probe
            .iter()
            .zip(reference)
            .map(|(&a, &b)| (f64::from(a), f64::from(b)));
        Some(match self {
            Metric::CosineSimilarity => {
                let (mut dot, mut aa, mut bb) = (0.0, 0.0, 0.0);
                for (a, b) in pairs {
                    dot += a * b;
                    aa += a * a;
                    bb += b * b;
                }
                let norms = aa.sqrt() * bb.sqrt();
                if norms > 0.0 {
                    (dot / norms).clamp(-1.0, 1.0)
                } else {
                    f64::NAN
                }
            }
            Metric::ChiSquareDistance => {
                0.5 * pairs
                    .filter(|(a, b)| a + b > 0.0)
                    .map(|(a, b)| (a - b).powi(2) / (a + b))
                    .sum::<f64>()
            }
            Metric::EuclideanDistance => pairs.map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt(),
        })
    }
}

/// True if `score` indicates more similarity than `other`; non-finite scores lose.
#[must_use]
pub fn is_better(metric: Metric, score: f64, other: f64) -> bool {
    if !score.is_finite() {
        return false;
    }
    if !other.is_finite() {
        return true;
    }
    match metric.direction() {
        Direction::HigherIsMoreSimilar => score > other,
        Direction::LowerIsMoreSimilar => score < other,
    }
}

/// True if `score` reaches `threshold`; the boundary is accepted, non-finite never.
#[must_use]
pub fn accepts(metric: Metric, threshold: f64, score: f64) -> bool {
    score.is_finite()
        && match metric.direction() {
            Direction::HigherIsMoreSimilar => score >= threshold,
            Direction::LowerIsMoreSimilar => score <= threshold,
        }
}

/// 1:1 verification: the best score of the probe against one user's templates.
///
/// `None` when there are no templates or an embedding length differs.
#[must_use]
pub fn verify(metric: Metric, probe: &[f32], references: &[Vec<f32>]) -> Option<f64> {
    let mut scores = references.iter().map(|r| metric.compare(probe, r));
    let mut best = scores.next()??;
    for score in scores {
        let score = score?;
        if is_better(metric, score, best) {
            best = score;
        }
    }
    Some(best)
}

/// 1:N identification: users with templates, best first; ties keep gallery order.
///
/// `None` when an embedding length differs.
#[must_use]
pub fn rank<'a>(
    metric: Metric,
    probe: &[f32],
    gallery: impl IntoIterator<Item = (&'a str, &'a [Vec<f32>])>,
) -> Option<Vec<(&'a str, f64)>> {
    let mut candidates = Vec::new();
    for (user, templates) in gallery {
        if !templates.is_empty() {
            candidates.push((user, verify(metric, probe, templates)?));
        }
    }
    let ascending = metric.direction() == Direction::LowerIsMoreSimilar;
    let key = |score: f64| -> (bool, f64) {
        if !score.is_finite() {
            (true, 0.0)
        } else if ascending {
            (false, score)
        } else {
            (false, -score)
        }
    };
    candidates.sort_by(|a, b| {
        key(a.1)
            .partial_cmp(&key(b.1))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Some(candidates)
}
