//! Tanh-MLP forward pass over preallocated ping-pong buffers, so inference does zero heap allocation and has a fixed, bounded cost.
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct LayerFile {
    inputs: usize,
    outputs: usize,
    weight: Vec<f64>,
    bias: Vec<f64>,
}

#[derive(Deserialize)]
struct StudentFile {
    format: String,
    task: String,
    n: usize,
    activation: String,
    action_scale: Vec<f64>,
    layers: Vec<LayerFile>,
}

#[derive(Debug)]
pub enum LoadError {
    Io(std::io::Error),
    Json(serde_json::Error),
    Invalid(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "read failed: {e}"),
            LoadError::Json(e) => write!(f, "bad JSON: {e}"),
            LoadError::Invalid(m) => write!(f, "invalid student: {m}"),
        }
    }
}
impl std::error::Error for LoadError {}

struct Layer {
    inputs: usize,
    outputs: usize,
    weight: Vec<f64>, // row-major [outputs][inputs], as torch stores it
    bias: Vec<f64>,
}

pub struct MlpPolicy {
    pub task: String,
    pub n: usize,
    /// Torque per unit of normalised action, per joint.
    pub action_scale: Vec<f64>,
    layers: Vec<Layer>,
    a: Vec<f64>,
    b: Vec<f64>,
}

impl MlpPolicy {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, LoadError> {
        Self::from_json(&std::fs::read_to_string(path).map_err(LoadError::Io)?)
    }

    /// Parse and validate every shape once, so the hot path can trust them.
    pub fn from_json(text: &str) -> Result<Self, LoadError> {
        let f: StudentFile = serde_json::from_str(text).map_err(LoadError::Json)?;
        let bad = |m: String| Err(LoadError::Invalid(m));
        if f.format != "qortex-student-v1" || f.activation != "tanh" {
            return bad(format!("unsupported format {} / activation {}", f.format, f.activation));
        }
        if f.layers.is_empty() || f.action_scale.len() != f.n {
            return bad("no layers or action_scale length != n".into());
        }
        let mut width = 2 * f.n;
        for (i, l) in f.layers.iter().enumerate() {
            if l.inputs != width || l.weight.len() != l.inputs * l.outputs || l.bias.len() != l.outputs {
                return bad(format!("layer {i} shape mismatch"));
            }
            width = l.outputs;
        }
        if width != f.n {
            return bad(format!("output width {width} != n {}", f.n));
        }
        let max = f.layers.iter().map(|l| l.outputs).chain([2 * f.n]).max().unwrap();
        Ok(Self {
            task: f.task,
            n: f.n,
            action_scale: f.action_scale,
            layers: f.layers.into_iter().map(|l| Layer { inputs: l.inputs, outputs: l.outputs, weight: l.weight, bias: l.bias }).collect(),
            a: vec![0.0; max],
            b: vec![0.0; max],
        })
    }

    pub fn obs_dim(&self) -> usize {
        2 * self.n
    }

    /// Raw (unclamped, normalised) action means; panics if slice lengths disagree with the model.
    pub fn forward(&mut self, obs: &[f64], out: &mut [f64]) {
        assert_eq!(obs.len(), self.obs_dim());
        assert_eq!(out.len(), self.n);
        self.a[..obs.len()].copy_from_slice(obs);
        let last = self.layers.len() - 1;
        for (i, l) in self.layers.iter().enumerate() {
            let (x, y) = (&self.a[..l.inputs], &mut self.b[..l.outputs]);
            for ((yo, row), bias) in y.iter_mut().zip(l.weight.chunks_exact(l.inputs)).zip(&l.bias) {
                let s = row.iter().zip(x).fold(*bias, |acc, (w, v)| acc + w * v);
                *yo = if i == last { s } else { s.tanh() };
            }
            std::mem::swap(&mut self.a, &mut self.b);
        }
        out.copy_from_slice(&self.a[..self.n]);
    }
}
