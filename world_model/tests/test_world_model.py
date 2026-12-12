"""End-to-end sim tests of the learned model: bounded multi-step prediction error on held-out rollouts and latent MPPI beating random actions in the real sim."""
import struct

import pytest
import torch

from qortex_wm.export import write_qwm
from qortex_wm.plan import LatentMPPI, episode_return, random_policy
from qortex_wm.sims import Pendulum, collect
from qortex_wm.train import Config, train

HORIZON = 10


@torch.no_grad()
def test_multistep_prediction_error_bounded_on_held_out(pendulum_model):
    m = pendulum_model
    obs, act, _ = collect(Pendulum(64, seed=999), 40)  # held out: seeds never seen in training
    pred = m.predict_obs(obs[:, 0], act[:, :HORIZON])
    err = ((pred - obs[:, 1 : HORIZON + 1]) / m.obs_sd).pow(2).mean((0, 2))
    hold = ((obs[:, :1] - obs[:, 1 : HORIZON + 1]) / m.obs_sd).pow(2).mean((0, 2))
    assert err.max() < ERR_BOUND, err
    assert err[-1] < 0.5 * hold[-1], (err[-1], hold[-1])  # beats "nothing changes" over the horizon


def test_latent_planning_beats_random_in_real_sim(pendulum_model):
    steps, envs = 60, 8
    rand = episode_return(Pendulum(envs, seed=5), random_policy(Pendulum(envs, seed=6)), steps)
    planner = LatentMPPI(pendulum_model, envs, samples=128, iters=2)
    planned = episode_return(Pendulum(envs, seed=5), planner.act, steps)
    assert planned > rand + PLAN_MARGIN, (planned, rand)


def test_export_layout_matches_model_shapes(pendulum_model, tmp_path):
    path = tmp_path / "m.qwm"
    write_qwm(pendulum_model, path)
    blob = path.read_bytes()
    assert blob[:4] == b"QWM1" and struct.unpack("<II", blob[4:12]) == (16, 1)
    params = sum(p.numel() for p in [*pendulum_model.transition.parameters(), *pendulum_model.reward.parameters()])
    assert len(blob) == 12 + 2 * 4 + 3 * 2 * 8 + 4 * params  # header, 2 layer counts, 3 (in,out) per MLP, f32 params


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_bf16_compiled_training_is_finite():
    _, _, terms, rate = train(Config(steps=200, compile=True))
    assert all(torch.isfinite(torch.tensor(v)) for v in terms.values()) and rate > 0
