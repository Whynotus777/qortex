//! Qortex student runtime: loads exported students and runs them as drop-in `Controller`s, keeping learned control inside the real-time loop.
pub mod controller;
pub mod policy;
pub mod sim;

pub use controller::{Controller, StudentController};
pub use policy::{LoadError, MlpPolicy};
