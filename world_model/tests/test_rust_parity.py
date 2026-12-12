"""Exports a trained model, rolls it out in the Rust crate's release binary and in torch, and requires agreement within 1e-5, so the CPU planner provably runs the same dynamics."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from qortex_wm.export import write_fixture, write_qwm

CRATE = Path(__file__).resolve().parents[1] / "qortex-wm-rs"


@pytest.fixture(scope="module")
def qwm_bin():
    if not shutil.which("cargo"):
        pytest.skip("cargo not installed")
    subprocess.run(["cargo", "build", "--release", "-j2", "--bin", "qwm"], cwd=CRATE, check=True)
    return CRATE / "target" / "release" / "qwm"


def test_rust_rollout_matches_torch(pendulum_model, qwm_bin, tmp_path):
    model_path, fixture_path = tmp_path / "m.qwm", tmp_path / "f.qwf"
    write_qwm(pendulum_model, model_path)
    zs, rs = write_fixture(pendulum_model, fixture_path, horizon=30, seed=4)
    out = subprocess.run([qwm_bin, "parity", model_path, fixture_path], capture_output=True, text=True, check=True).stdout
    rust = np.array([[float(v) for v in line.split()] for line in out.splitlines()])
    assert rust.shape == (30, pendulum_model.z_dim + 1)
    assert np.abs(rust[:, :-1] - zs.numpy()).max() < 1e-5
    assert np.abs(rust[:, -1] - rs.numpy()).max() < 1e-5
