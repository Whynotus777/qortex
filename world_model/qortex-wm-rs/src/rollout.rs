//! Residual latent transition plus reward head with reusable scratch buffers, giving allocation-free single rollouts and batched sequence scoring for sampling planners.
use crate::mlp::{LoadError, Mlp, Reader};

pub struct WorldModel {
    pub z_dim: usize,
    pub a_dim: usize,
    transition: Mlp,
    reward: Mlp,
}

/// Preallocated working memory; build once per planning thread with `Scratch::new`.
pub struct Scratch {
    za: Vec<f32>,
    z: Vec<f32>,
    s0: Vec<f32>,
    s1: Vec<f32>,
}

impl Scratch {
    pub fn new(m: &WorldModel) -> Self {
        let width = m.transition.width.max(m.reward.width);
        Scratch { za: vec![0.0; m.z_dim + m.a_dim], z: vec![0.0; m.z_dim], s0: vec![0.0; width], s1: vec![0.0; width] }
    }
}

impl WorldModel {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, LoadError> {
        let mut r = Reader(bytes);
        if r.take(4)? != b"QWM1" {
            return Err(LoadError::BadMagic);
        }
        let (z_dim, a_dim) = (r.u32()?, r.u32()?);
        let (transition, reward) = (Mlp::parse(&mut r)?, Mlp::parse(&mut r)?);
        let za = z_dim + a_dim;
        if transition.inputs() != za || reward.inputs() != za {
            return Err(LoadError::Shape("MLP input != z_dim + a_dim"));
        }
        if transition.outputs() != z_dim || reward.outputs() != 1 {
            return Err(LoadError::Shape("transition must output z_dim, reward must output 1"));
        }
        Ok(WorldModel { z_dim, a_dim, transition, reward })
    }

    /// Advances `z` in place by one action and returns the predicted reward for (z, a).
    pub fn step(&self, s: &mut Scratch, z: &mut [f32], a: &[f32]) -> f32 {
        s.za[..self.z_dim].copy_from_slice(z);
        s.za[self.z_dim..].copy_from_slice(a);
        let r = self.reward.forward(&s.za, &mut s.s0, &mut s.s1)[0];
        let dz = self.transition.forward(&s.za, &mut s.s0, &mut s.s1);
        z.iter_mut().zip(dz).for_each(|(z, d)| *z += d);
        r
    }

    /// Rolls `z0` through `actions` (H*a_dim), writing each next latent to `latents` (H*z_dim) and each reward to `rewards` (H).
    pub fn rollout(&self, s: &mut Scratch, z0: &[f32], actions: &[f32], latents: &mut [f32], rewards: &mut [f32]) {
        let mut z = std::mem::take(&mut s.z);
        z.copy_from_slice(z0);
        for ((a, out), r) in actions.chunks_exact(self.a_dim).zip(latents.chunks_exact_mut(self.z_dim)).zip(rewards) {
            *r = self.step(s, &mut z, a);
            out.copy_from_slice(&z);
        }
        s.z = z;
    }

    /// Scores N action sequences (N*H*a_dim) from `z0` by summed predicted reward, writing N returns.
    pub fn score(&self, s: &mut Scratch, z0: &[f32], horizon: usize, seqs: &[f32], returns: &mut [f32]) {
        let mut z = std::mem::take(&mut s.z);
        for (seq, ret) in seqs.chunks_exact(horizon * self.a_dim).zip(returns) {
            z.copy_from_slice(z0);
            *ret = seq.chunks_exact(self.a_dim).map(|a| self.step(s, &mut z, a)).sum();
        }
        s.z = z;
    }
}
