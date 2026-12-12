"""Physics sanity and property tests for the batched sims, so the world model is only ever trained on dynamics that obey their stated invariants."""
import math

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from qortex_wm.sims import Pendulum, Reacher, collect


def test_pendulum_upright_rest_is_equilibrium_with_zero_reward():
    sim = Pendulum(4)
    sim.th.zero_(), sim.thd.zero_()
    for _ in range(50):
        _, r = sim.step(torch.zeros(4, 1))
    assert torch.allclose(sim.th, torch.zeros(4)) and torch.allclose(r, torch.zeros(4))


def test_pendulum_falls_from_hanging_offset_back_toward_bottom():
    sim = Pendulum(1)
    sim.th.fill_(math.pi - 0.3), sim.thd.zero_()
    sim.step(torch.zeros(1, 1))
    assert sim.thd.item() > 0  # gravity pulls toward theta = pi (hanging)


def test_reacher_reward_is_negative_distance_at_zero_action():
    sim = Reacher(16, seed=3)
    dist = (sim.ee() - sim.target).norm(dim=-1)
    _, r = sim.step(torch.zeros(16, 2))
    assert torch.allclose(r, -dist)
    assert (sim.ee().norm(dim=-1) <= 2 + 1e-5).all()


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10_000), cls=st.sampled_from([Pendulum, Reacher]))
def test_rollouts_bounded_and_deterministic(seed, cls):
    obs, act, rew = collect(cls(8, seed=seed), 40)
    again = collect(cls(8, seed=seed), 40)
    assert all(torch.equal(a, b) for a, b in zip((obs, act, rew), again))
    assert torch.isfinite(obs).all() and act.abs().max() <= 1
    unit = obs[..., 0] ** 2 + obs[..., 1 if cls is Pendulum else 2] ** 2
    assert torch.allclose(unit, torch.ones_like(unit), atol=1e-5)
    speed = obs[..., 2] if cls is Pendulum else obs[..., 4:6]
    assert speed.abs().max() <= cls.max_speed
