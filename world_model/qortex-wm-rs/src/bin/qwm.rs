//! CLI over the crate: `parity` prints a fixture's rollout for Python to diff and `bench` times batched scoring, so both correctness and CPU planning throughput are checkable from scripts.
use qortex_wm::{fixture::Fixture, Scratch, WorldModel};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: qwm parity <model.qwm> <fixture.qwf> | qwm bench <model.qwm> [samples] [horizon]";
    let (mode, path) = (args.get(1).ok_or(usage)?, args.get(2).ok_or(usage)?);
    let m = WorldModel::from_bytes(&std::fs::read(path)?)?;
    let mut s = Scratch::new(&m);
    match mode.as_str() {
        "parity" => {
            let f = Fixture::from_bytes(&std::fs::read(args.get(3).ok_or(usage)?)?, m.z_dim, m.a_dim)?;
            let (mut zs, mut rs) = (vec![0.0; f.horizon * m.z_dim], vec![0.0; f.horizon]);
            m.rollout(&mut s, &f.z0, &f.actions, &mut zs, &mut rs);
            for (z, r) in zs.chunks(m.z_dim).zip(&rs) {
                println!("{} {:e}", z.iter().map(|v| format!("{v:e}")).collect::<Vec<_>>().join(" "), r);
            }
        }
        "bench" => {
            let n: usize = args.get(3).map_or(Ok(1024), |v| v.parse())?;
            let h: usize = args.get(4).map_or(Ok(15), |v| v.parse())?;
            let seqs: Vec<f32> = (0..n * h * m.a_dim).map(|i| ((i * 2654435761) % 2001) as f32 / 1000.0 - 1.0).collect();
            let (z0, mut ret) = (vec![0.1; m.z_dim], vec![0.0; n]);
            m.score(&mut s, &z0, h, &seqs, &mut ret);
            let t = Instant::now();
            let reps = 5;
            for _ in 0..reps {
                m.score(&mut s, &z0, h, &seqs, &mut ret);
            }
            let secs = t.elapsed().as_secs_f64() / reps as f64;
            println!("score {n} seqs x {h} steps: {:.3} ms/plan-iter, {:.0} latent steps/s (1 thread)", secs * 1e3, (n * h) as f64 / secs);
        }
        _ => return Err(usage.into()),
    }
    Ok(())
}
