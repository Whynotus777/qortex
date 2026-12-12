//! Loads the Python-exported latent transition and reward MLPs and rolls latents forward with no heap allocation on the hot path, so a CPU planner can score thousands of action sequences inside a control tick.
pub mod fixture;
pub mod mlp;
pub mod rollout;

pub use mlp::{LoadError, Mlp};
pub use rollout::{Scratch, WorldModel};
