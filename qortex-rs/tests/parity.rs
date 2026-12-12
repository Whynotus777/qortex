//! Proves Rust inference equals the Python float64 reference within 1e-5, so the student deployed is the student evaluated.
mod common;
use qortex_rs::MlpPolicy;
use serde::Deserialize;

#[derive(Deserialize)]
struct Vectors {
    obs: Vec<Vec<f64>>,
    mean: Vec<Vec<f64>>,
}

fn check(task: &str) {
    let mut p = MlpPolicy::load(common::fixture(&format!("{task}.json"))).unwrap();
    let v: Vectors = serde_json::from_str(&std::fs::read_to_string(common::fixture(&format!("{task}.vectors.json"))).unwrap()).unwrap();
    assert!(v.obs.len() >= 32);
    let mut out = vec![0.0; p.n];
    let mut worst: f64 = 0.0;
    for (o, want) in v.obs.iter().zip(&v.mean) {
        p.forward(o, &mut out);
        worst = out.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(worst, f64::max);
    }
    assert!(worst < 1e-5, "{task}: max |rust - python| = {worst:e}");
}

#[test]
fn pendulum_matches_python() {
    check("pendulum");
}

#[test]
fn arm_matches_python() {
    check("arm");
}
