"""Shares one small CPU-trained world model per sim across tests, so each expensive fit runs once per session."""
import pytest
import torch

from qortex_wm.train import Config, train

SMALL = dict(n_envs=64, episode=150, steps=600, hidden=64, batch=128, z_dim=16)


def _fit(env):
    torch.set_num_threads(2)
    return train(Config(env=env, **SMALL), device=torch.device("cpu"))[0]


@pytest.fixture(scope="session")
def pendulum_model():
    return _fit("pendulum")


@pytest.fixture(scope="session")
def reacher_model():
    return _fit("reacher")
