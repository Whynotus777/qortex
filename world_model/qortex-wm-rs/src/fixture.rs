//! Parses the Python-written .qwf reference rollout so the CLI and cargo tests check Rust against torch from one shared reader.
use crate::mlp::{LoadError, Reader};

pub struct Fixture {
    pub horizon: usize,
    pub z0: Vec<f32>,
    pub actions: Vec<f32>,
    pub latents: Vec<f32>,
    pub rewards: Vec<f32>,
}

impl Fixture {
    pub fn from_bytes(bytes: &[u8], z_dim: usize, a_dim: usize) -> Result<Self, LoadError> {
        let mut r = Reader(bytes);
        if r.take(4)? != b"QWF1" {
            return Err(LoadError::BadMagic);
        }
        let h = r.u32()?;
        Ok(Fixture { horizon: h, z0: r.f32s(z_dim)?, actions: r.f32s(h * a_dim)?, latents: r.f32s(h * z_dim)?, rewards: r.f32s(h)? })
    }
}
