"""Shared fixtures: trains one small parent and students per session so every pytest check reuses a single CPU-sized pipeline run."""
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
torch.set_num_threads(2)  # shared box: keep each test process to two cores

from qortex_distill import distill  # noqa: E402

CFG = replace(distill.PRESETS["cpu"], width=64, parent_steps=400, parent_batch=512, dagger_iters=3, dagger_envs=32, rollout_steps=200, student_epochs=2)


@pytest.fixture(scope="session")
def parent():
    torch.manual_seed(0)
    return distill.train_parent(CFG, torch.device("cpu"), log=lambda *_: None)


@pytest.fixture(scope="session")
def students(parent):
    return {task: distill.dagger(CFG, parent, task, torch.device("cpu"), log=lambda *_: None) for task in ("pendulum", "arm")}
