//! Mirrors the control loop's `Controller` trait and wraps a student in it, so a learned policy replaces the PD law with no loop changes.
use crate::policy::{LoadError, MlpPolicy};
use std::path::Path;

/// Same signature as quantum-control-core's `Controller` (github.com/Whynotus777/quantum-robotics-control-loop).
pub trait Controller<const N: usize> {
    fn step(&mut self, measured: &[f64; N], velocity: &[f64; N], target: &[f64; N], dt: f64) -> [f64; N];
    fn reset(&mut self) {}
}

/// Builds obs = [target - q, qd], runs the student, clamps to [-1, 1] and scales to torque.
pub struct StudentController<const N: usize> {
    policy: MlpPolicy,
    obs: Vec<f64>,
}

impl<const N: usize> StudentController<N> {
    pub fn new(policy: MlpPolicy) -> Result<Self, LoadError> {
        if policy.n != N {
            return Err(LoadError::Invalid(format!("student has {} joints, controller expects {N}", policy.n)));
        }
        Ok(Self { obs: vec![0.0; 2 * N], policy })
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, LoadError> {
        Self::new(MlpPolicy::load(path)?)
    }
}

impl<const N: usize> Controller<N> for StudentController<N> {
    fn step(&mut self, measured: &[f64; N], velocity: &[f64; N], target: &[f64; N], _dt: f64) -> [f64; N] {
        for i in 0..N {
            self.obs[i] = target[i] - measured[i];
            self.obs[N + i] = velocity[i];
        }
        let mut out = [0.0; N];
        self.policy.forward(&self.obs, &mut out);
        for (o, s) in out.iter_mut().zip(&self.policy.action_scale) {
            *o = o.clamp(-1.0, 1.0) * s;
        }
        out
    }
}
