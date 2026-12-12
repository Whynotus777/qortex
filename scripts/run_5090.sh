#!/usr/bin/env bash
# One command on the RTX 5090 box: CUDA venv, full-size distillation, export, Rust release build, all tests and latency bench, summary.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/rtx5090}

python3 -m venv .venv-5090
. .venv-5090/bin/activate
pip install -q --upgrade pip
pip install -q "torch>=2.7" --index-url https://download.pytorch.org/whl/cu128   # cu128 wheels include Blackwell sm_120
pip install -q numpy pytest hypothesis
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA not visible to torch"
print("GPU:", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0), "torch", torch.__version__)
PY

python -m qortex_distill.train --preset rtx5090 --out "$OUT" | tee "$OUT.train.log"

python -m pytest tests/distill -q | tee "$OUT.pytest.log"

cd qortex-rs
cargo build --release
cargo test --release | tee "../$OUT.cargo.log"                          # committed CPU fixtures
QORTEX_STUDENTS="../$OUT/students" cargo test --release --test parity --test closed_loop --test realtime | tee -a "../$OUT.cargo.log"   # the fresh 5090 students
./target/release/bench "../$OUT/students" | tee "../$OUT.bench.log"
cd ..

python - "$OUT" <<'PY'
import json, sys
m = json.load(open(f"{sys.argv[1]}/metrics.json"))
print(f"\n== summary ({m.get('gpu', m['device'])}) parent {m['parent_params']:,} params, {m['parent_seconds']:.0f}s")
for t in ("pendulum", "arm"):
    r = m[t]
    print(f"{t}: student {r['student_params']} params | success parent {r['eval_parent']['success']:.3f} student {r['eval_student']['success']:.3f} | "
          f"match mean {r['match_vs_parent']['mean']:.4f} max {r['match_vs_parent']['max']:.4f} | final DAgger loss {r['dagger'][-1]['loss']:.4f} | {r['seconds']:.0f}s")
PY
grep -h "test result" "$OUT.pytest.log" "$OUT.cargo.log" || true
tail -n 2 "$OUT.pytest.log"; cat "$OUT.bench.log"
