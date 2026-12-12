//! Release-mode latency benchmark for one student control step, reporting the percentiles a 1-2 kHz loop budget is judged on.
use qortex_rs::{Controller, StudentController};
use std::time::Instant;

fn run<const N: usize>(path: &str, iters: usize) {
    let mut c = StudentController::<N>::load(path).expect("load student");
    let (mut q, qd, target) = ([0.1; N], [0.0; N], [0.0; N]);
    let mut ns = Vec::with_capacity(iters);
    for i in 0..iters {
        q[0] = 0.1 + (i % 100) as f64 * 1e-3;
        let t = Instant::now();
        std::hint::black_box(c.step(std::hint::black_box(&q), &qd, &target, 0.01));
        ns.push(t.elapsed().as_nanos() as u64);
    }
    ns.sort_unstable();
    let p = |x: f64| ns[((ns.len() - 1) as f64 * x) as usize];
    println!("{path}: n={iters} p50={}ns p99={}ns p99.9={}ns max={}ns", p(0.5), p(0.99), p(0.999), ns[ns.len() - 1]);
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures").into());
    run::<1>(&format!("{dir}/pendulum.json"), 200_000);
    run::<3>(&format!("{dir}/arm.json"), 200_000);
}
