//! Dense tanh MLP parsed from the little-endian .qwm layout whose forward pass writes into caller buffers, so inference never touches the allocator.
use std::fmt;

#[derive(Debug)]
pub enum LoadError {
    Truncated,
    BadMagic,
    Shape(&'static str),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            LoadError::Truncated => write!(f, "file ends early"),
            LoadError::BadMagic => write!(f, "not a QWM1 file"),
            LoadError::Shape(what) => write!(f, "inconsistent shape: {what}"),
        }
    }
}

impl std::error::Error for LoadError {}

/// Cursor over little-endian bytes.
pub(crate) struct Reader<'a>(pub(crate) &'a [u8]);

impl Reader<'_> {
    pub(crate) fn take(&mut self, n: usize) -> Result<&[u8], LoadError> {
        if self.0.len() < n {
            return Err(LoadError::Truncated);
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Ok(head)
    }

    pub(crate) fn u32(&mut self) -> Result<usize, LoadError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }

    pub(crate) fn f32s(&mut self, n: usize) -> Result<Vec<f32>, LoadError> {
        let bytes = self.take(n.checked_mul(4).ok_or(LoadError::Truncated)?)?;
        Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

struct Layer {
    inp: usize,
    out: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Layer {
    fn apply(&self, x: &[f32], y: &mut [f32], tanh: bool) {
        for (o, (row, bias)) in self.w.chunks_exact(self.inp).zip(&self.b).enumerate() {
            let v = bias + row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>();
            y[o] = if tanh { v.tanh() } else { v };
        }
    }
}

pub struct Mlp {
    layers: Vec<Layer>,
    /// Widest layer output: the size each scratch buffer passed to `forward` must have.
    pub width: usize,
}

impl Mlp {
    pub(crate) fn parse(r: &mut Reader) -> Result<Self, LoadError> {
        let n = r.u32()?;
        if n == 0 {
            return Err(LoadError::Shape("MLP with no layers"));
        }
        let mut layers: Vec<Layer> = Vec::with_capacity(n);
        for _ in 0..n {
            let (inp, out) = (r.u32()?, r.u32()?);
            if layers.last().is_some_and(|prev| prev.out != inp) {
                return Err(LoadError::Shape("layer input != previous output"));
            }
            layers.push(Layer { inp, out, w: r.f32s(inp * out)?, b: r.f32s(out)? });
        }
        let width = layers.iter().map(|l| l.out).max().unwrap();
        Ok(Mlp { layers, width })
    }

    pub fn inputs(&self) -> usize {
        self.layers[0].inp
    }

    pub fn outputs(&self) -> usize {
        self.layers[self.layers.len() - 1].out
    }

    /// Runs the network on `x`, ping-ponging between two `width`-sized buffers; returns the output slice.
    pub fn forward<'s>(&self, x: &[f32], mut cur: &'s mut [f32], mut nxt: &'s mut [f32]) -> &'s [f32] {
        let last = self.layers.len() - 1;
        self.layers[0].apply(x, cur, last > 0);
        for (i, l) in self.layers.iter().enumerate().skip(1) {
            l.apply(&cur[..l.inp], nxt, i < last);
            std::mem::swap(&mut cur, &mut nxt);
        }
        &cur[..self.layers[last].out]
    }
}
