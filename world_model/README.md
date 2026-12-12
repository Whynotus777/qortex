# Qortex world model

The world-model half of the Qortex parent model: learn latent dynamics from batched torch sims, plan in
imagination with MPPI, and export the latent transition to a Rust crate for allocation-free CPU rollouts.

```
qortex_wm/sims.py     batched torch pendulum and two-link reacher
qortex_wm/model.py    encoder, residual latent transition, decoder, reward head, multi-step loss
qortex_wm/train.py    data collection and training (bf16 + torch.compile on CUDA), CLI with cpu/5090 presets
qortex_wm/plan.py     latent MPPI and real-sim evaluation
qortex_wm/export.py   .qwm weight export and .qwf parity fixtures
qortex-wm-rs/         Rust crate: loader, allocation-free rollout and batched scoring, `qwm` CLI
tests/                pytest: sim invariants, held-out multi-step error, planning vs random, Rust parity
```

## Run on CPU

```bash
cd world_model
python -m pytest -q                                  # needs torch, numpy, pytest, hypothesis
(cd qortex-wm-rs && cargo test --release)
python -m qortex_wm.train --env reacher --out wm_reacher.qwm
qortex-wm-rs/target/release/qwm bench wm_reacher.qwm 1024 15
```

## Run on RTX 5090

```bash
cd world_model && ./scripts/run_5090.sh
```

It creates `.venv5090` with torch>=2.7 from the cu128 index (Blackwell sm_120), builds and tests the Rust
crate, runs pytest (including the CUDA-only bf16 + torch.compile test), trains both sims with the `5090`
preset (4096 envs, batch 8192, 16-step windows, 1024-wide MLPs, 20k steps), exports `wm_*.qwm` and
benchmarks Rust scoring of 4096 sequences x 16 steps. The 5090 preset sizes are an ASSUMPTION from
arithmetic and have not been measured on the card yet.

## Export format

See the docstring of `qortex_wm/export.py`. Transition: `z' = z + T([z, a])`; reward: `r = R([z, a])`;
tanh hidden layers, linear output, f32 little-endian.
