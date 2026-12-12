#!/usr/bin/env bash
# One command for the RTX 5090 box: builds a cu128 venv and the Rust crate, runs every test, trains both world models at 5090 size and benchmarks Rust CPU planning.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=.venv5090
[ -d "$VENV" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install -q "torch>=2.7" --index-url https://download.pytorch.org/whl/cu128
"$VENV/bin/pip" install -q numpy pytest hypothesis
"$VENV/bin/python" -c "import torch; assert torch.cuda.is_available(), 'CUDA not visible'; print('GPU:', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
(cd qortex-wm-rs && cargo build --release && cargo test --release)
"$VENV/bin/python" -m pytest -q
for env in pendulum reacher; do
  "$VENV/bin/python" -m qortex_wm.train --preset 5090 --env "$env" --out "wm_$env.qwm" | tee "train_$env.log"
done
qortex-wm-rs/target/release/qwm bench wm_pendulum.qwm 4096 16 | tee bench_rust.log
echo "== summary =="
grep -h "steps/s" train_*.log | cut -c1-300
cat bench_rust.log
