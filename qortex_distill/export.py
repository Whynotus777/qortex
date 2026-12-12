"""Exports a student to dependency-free JSON (weights plus task constants) and float64 reference vectors, so the Rust crate loads and verifies it with no Python at runtime."""
import json
from pathlib import Path

import torch

from . import sim
from .models import Student

FORMAT = "qortex-student-v1"


def to_dict(student: Student, task: str) -> dict:
    t = sim.TASKS[task]
    linears = [m for m in student.net if isinstance(m, torch.nn.Linear)]
    return {
        "format": FORMAT,
        "task": task,
        "n": t.n,
        "activation": "tanh",
        "action_scale": list(t.umax),
        "layers": [
            {"inputs": m.in_features, "outputs": m.out_features, "weight": m.weight.detach().cpu().flatten().tolist(), "bias": m.bias.detach().cpu().tolist()}
            for m in linears
        ],
    }


def save(student: Student, task: str, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_dict(student, task)))


def load(path: Path) -> Student:
    d = json.loads(Path(path).read_text())
    assert d["format"] == FORMAT, d["format"]
    s = Student(d["n"], tuple(l["outputs"] for l in d["layers"][:-1]))
    linears = [m for m in s.net if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for m, l in zip(linears, d["layers"]):
            m.weight.copy_(torch.tensor(l["weight"]).view(l["outputs"], l["inputs"]))
            m.bias.copy_(torch.tensor(l["bias"]))
    return s.eval()


def reference_vectors(student: Student, task: str, path: Path, count=64, seed=11):
    """Random obs and the float64 forward pass of the exported weights: the parity oracle for cargo test."""
    t = sim.TASKS[task]
    g = torch.Generator().manual_seed(seed)
    o = torch.cat([(torch.rand(count, t.n, generator=g) * 2 - 1) * 1.5 * t.init_q, (torch.rand(count, t.n, generator=g) * 2 - 1) * 3 * t.init_qd], -1).double()
    with torch.no_grad():
        out = student.double()(o)[0]
    student.float()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"task": task, "obs": o.tolist(), "mean": out.tolist()}))
