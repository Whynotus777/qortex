# Qortex

Model routing and a cloud-to-robot policy pipeline, in one API:
**route → fine-tune → distill → evaluate in sim → gated deploy → on-robot runtime → telemetry.**

"Qortex" is a working name.

```
server/        FastAPI control plane (API, inline worker, serves the docs site)
qortex_core/   sim tasks (MuJoCo), training, distillation, policy format, job runner
worker/        optional remote worker (run jobs on another machine)
sdk/           Python SDK + numpy-only on-robot runtime
docs/          docs site source (MkDocs Material)
examples/      sim_robot.py: a stand-in robot that runs the real runtime
tests/e2e.py   full pipeline test for arm, mobile base, drone and a custom robot
```

## Run it

```bash
pip install -r requirements.txt
python scripts/build_docs.py
uvicorn server.app:app --port 8000
python tests/e2e.py http://localhost:8000
```

Docs are then at http://localhost:8000, the interactive API reference at `/reference`.

## Deploy

Vercel: import the repo, add a Postgres database from the Storage tab, redeploy, add a domain.
Details and the container option are in `docs/self-hosting.md`.

## What is real and what is not

Real and tested end to end: the router, sim data generation, fine-tuning, distillation with int8
quantization, sim evals, the deploy gate, rollback, hosted inference, the runtime, telemetry,
remote workers. All for the small built-in `qortex/mlp-bc` policy family.

Not built: training or serving VLA models (they are catalogued and routed, and their jobs wait
for a GPU backend), custom sim twins, a dashboard, billing, hardened auth. Third-party model
specs in `server/catalog.json` are approximate and unverified. See `docs/limits.md`.


## Distillation to Rust (rtx5090-sprint branch)

`qortex_distill/` trains one multi-task parent policy in batched torch sims and distills it with DAgger into tiny students. `qortex-rs/` runs those students as an allocation-free `Controller` for the Rust control loop. The design is in `docs/SPEC_5090.md`.

CPU (small config, any machine):

```bash
python -m qortex_distill.train --preset cpu --out runs/cpu
python -m pytest tests/distill -q
(cd qortex-rs && cargo test -j2 && cargo run --release --bin bench)
```

## Run on RTX 5090

Needs an NVIDIA driver recent enough for CUDA 12.8, Python 3.11+ and a Rust toolchain. Then run:

```bash
git clone -b rtx5090-sprint https://github.com/Whynotus777/qortex && cd qortex && bash scripts/run_5090.sh
```

It creates `.venv-5090`, installs `torch>=2.7` from the cu128 index (needed for Blackwell sm_120), and trains the `rtx5090` preset: a parent of about 68M parameters, bf16 autocast, `torch.compile`, 65k-state batches and 16k parallel sim environments. It then exports the students, builds `qortex-rs` in release mode, runs pytest (including the GPU-only test) and cargo test on the new students, benchmarks the Rust latency, and prints a summary. The outputs go to `runs/rtx5090/`, and a rerun resumes from its checkpoints.

