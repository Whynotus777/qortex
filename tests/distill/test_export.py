"""Export checks: JSON round-trips bit-for-bit in float32, reference vectors reproduce, and the committed Rust fixtures load, so Python and Rust run the same student."""
from pathlib import Path

import pytest
import torch

from qortex_distill import export

FIXTURES = Path(__file__).resolve().parents[2] / "qortex-rs" / "tests" / "fixtures"


def test_json_round_trip_is_exact(students, tmp_path):
    for task, (student, _) in students.items():
        export.save(student, task, tmp_path / f"{task}.json")
        back = export.load(tmp_path / f"{task}.json")
        o = torch.randn(256, 2 * back.net[0].in_features // 2)
        assert torch.equal(student(o)[0], back(o)[0]), task


def test_reference_vectors_reproduce(students, tmp_path):
    import json

    student, _ = students["arm"]
    export.reference_vectors(student, "arm", tmp_path / "v.json")
    v = json.loads((tmp_path / "v.json").read_text())
    out = student.double()(torch.tensor(v["obs"], dtype=torch.float64))[0]
    student.float()
    assert torch.allclose(out, torch.tensor(v["mean"], dtype=torch.float64), atol=1e-12)


@pytest.mark.parametrize("task", ["pendulum", "arm"])
def test_committed_rust_fixtures_load(task):
    s = export.load(FIXTURES / f"{task}.json")
    assert s.net[-1].out_features == {"pendulum": 1, "arm": 3}[task]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (RTX 5090)")
def test_bf16_compiled_parent_step_on_gpu():
    from dataclasses import replace

    from qortex_distill import distill

    cfg = replace(distill.PRESETS["rtx5090"], parent_steps=3, width=512, depth=2)
    parent = distill.train_parent(cfg, torch.device("cuda"), log=lambda *_: None)
    o = torch.zeros(4, 2, device="cuda")
    assert torch.isfinite(distill.teacher_fn(parent, "pendulum", torch.device("cuda"))(o)[0]).all()
