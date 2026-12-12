//! Checks Rust rollouts against the committed torch reference fixture to 1e-5 and rejects malformed exports, so a format or math drift fails cargo test without Python.
use qortex_wm::{fixture::Fixture, LoadError, Scratch, WorldModel};

const MODEL: &[u8] = include_bytes!("../fixtures/parity.qwm");
const FIXTURE: &[u8] = include_bytes!("../fixtures/parity.qwf");

fn load() -> (WorldModel, Fixture) {
    let m = WorldModel::from_bytes(MODEL).unwrap();
    let f = Fixture::from_bytes(FIXTURE, m.z_dim, m.a_dim).unwrap();
    (m, f)
}

fn max_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn rollout_matches_torch() {
    let (m, f) = load();
    let mut s = Scratch::new(&m);
    let (mut zs, mut rs) = (vec![0.0; f.latents.len()], vec![0.0; f.horizon]);
    m.rollout(&mut s, &f.z0, &f.actions, &mut zs, &mut rs);
    assert!(max_err(&zs, &f.latents) < 1e-5, "latent err {}", max_err(&zs, &f.latents));
    assert!(max_err(&rs, &f.rewards) < 1e-5, "reward err {}", max_err(&rs, &f.rewards));
}

#[test]
fn score_equals_summed_rollout_rewards() {
    let (m, f) = load();
    let mut s = Scratch::new(&m);
    let seqs: Vec<f32> = f.actions.iter().chain(f.actions.iter().rev()).copied().collect();
    let mut ret = [0.0; 2];
    m.score(&mut s, &f.z0, f.horizon, &seqs, &mut ret);
    let (mut zs, mut rs) = (vec![0.0; f.latents.len()], vec![0.0; f.horizon]);
    m.rollout(&mut s, &f.z0, &f.actions, &mut zs, &mut rs);
    assert!((ret[0] - rs.iter().sum::<f32>()).abs() < 1e-4);
    assert_ne!(ret[0], ret[1], "different sequences should score differently");
}

#[test]
fn rejects_bad_exports() {
    assert!(matches!(WorldModel::from_bytes(b"NOPE"), Err(LoadError::BadMagic)));
    for cut in [3, 12, MODEL.len() / 2, MODEL.len() - 1] {
        assert!(matches!(WorldModel::from_bytes(&MODEL[..cut]), Err(LoadError::Truncated)), "cut at {cut}");
    }
    let mut wrong_dim = MODEL.to_vec();
    wrong_dim[4] += 1; // z_dim no longer matches the MLP shapes
    assert!(matches!(WorldModel::from_bytes(&wrong_dim), Err(LoadError::Shape(_))));
}
