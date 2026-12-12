//! End-to-end sim: the Rust student closes the loop on the Rust pendulum and arm and must settle every start state, the deployment acceptance test.
mod common;
use qortex_rs::sim::{Task, ARM, PENDULUM};
use qortex_rs::{Controller, StudentController};

/// Runs `steps` control ticks from (q0, target); returns the final max |target - q| and max |qd|.
fn settle<const N: usize>(task: &Task<N>, c: &mut impl Controller<N>, q0: [f64; N], target: [f64; N], steps: usize) -> (f64, f64) {
    let (mut q, mut qd) = (q0, [0.0; N]);
    for _ in 0..steps {
        let u = c.step(&q, &qd, &target, task.dt);
        task.step(&mut q, &mut qd, &u);
    }
    let err = (0..N).map(|i| (target[i] - q[i]).abs()).fold(0.0, f64::max);
    (err, qd.iter().map(|v| v.abs()).fold(0.0, f64::max))
}

#[test]
fn student_balances_pendulum_from_every_start() {
    let mut c = StudentController::<1>::load(common::fixture("pendulum.json")).unwrap();
    for i in 0..=12 {
        let q0 = -0.6 + 0.1 * i as f64;
        let (err, vel) = settle(&PENDULUM, &mut c, [q0], [0.0], 300);
        assert!(err < 0.05 && vel < 0.1, "q0={q0}: err={err} vel={vel}");
    }
}

#[test]
fn student_reaches_arm_targets() {
    let mut c = StudentController::<3>::load(common::fixture("arm.json")).unwrap();
    let starts = [[0.0, 0.0, 0.0], [0.5, -0.5, 0.3], [-0.8, 0.2, 0.9], [0.9, 0.9, -0.9]];
    let targets = [[0.5, -0.3, 0.2], [-0.4, 0.6, -0.8], [0.0, 0.0, 0.0], [0.2, 0.1, -0.1]];
    for (q0, t) in starts.iter().zip(&targets) {
        let (err, _) = settle(&ARM, &mut c, *q0, *t, 300);
        assert!(err < 0.05, "start {q0:?} target {t:?}: err={err}");
    }
}

#[test]
fn uncontrolled_pendulum_falls() {
    struct Zero;
    impl Controller<1> for Zero {
        fn step(&mut self, _: &[f64; 1], _: &[f64; 1], _: &[f64; 1], _: f64) -> [f64; 1] {
            [0.0]
        }
    }
    let (err, _) = settle(&PENDULUM, &mut Zero, [0.1], [0.0], 300);
    assert!(err > 1.0, "the sim must be unstable without control, err={err}");
}
