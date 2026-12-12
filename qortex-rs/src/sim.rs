//! Rust twin of qortex_distill/sim.py (same constants and semi-implicit Euler), so closed-loop tests exercise the student exactly as Python trained it.
pub struct Task<const N: usize> {
    pub inertia: [f64; N],
    pub damping: f64,
    pub umax: [f64; N],
    pub gravity: f64,
    pub dt: f64,
}

/// ASSUMPTION: illustrative parameters, identical to PENDULUM in sim.py.
pub const PENDULUM: Task<1> = Task { inertia: [1.0], damping: 0.1, umax: [30.0], gravity: 9.81, dt: 0.01 };
/// ASSUMPTION: illustrative parameters, identical to ARM in sim.py.
pub const ARM: Task<3> = Task { inertia: [0.5, 0.3, 0.1], damping: 0.5, umax: [15.0, 10.0, 5.0], gravity: 0.0, dt: 0.01 };

impl<const N: usize> Task<N> {
    /// qdd = g*sin(q) + clip(u)/I - b*qd; qd += dt*qdd; q += dt*qd.
    pub fn step(&self, q: &mut [f64; N], qd: &mut [f64; N], u: &[f64; N]) {
        for i in 0..N {
            let u = u[i].clamp(-self.umax[i], self.umax[i]);
            qd[i] += self.dt * (self.gravity * q[i].sin() + u / self.inertia[i] - self.damping * qd[i]);
            q[i] += self.dt * qd[i];
        }
    }
}
