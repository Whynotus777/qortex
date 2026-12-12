"""Shares one small CPU-trained pendulum world model across tests, so the expensive fit runs once per session."""
import pytest
import torch

from qortex_wm.train import Config, train

SMALL = Config(env="pendulum", n_envs=64, episode=150, steps=600, hidden=64, batch=128, z_dim=16)


@pytest.fixture(scope="session")
def pendulum_model():
    torch.set_num_threads(2)
    return train(SMALL, device=torch.device("cpu"))[0]
