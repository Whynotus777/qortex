"""Sim checks: the expert solves both tasks, control is necessary, batching is exact and torque limits hold, so distillation targets are trustworthy."""
import torch
from hypothesis import given, settings, strategies as st

from qortex_distill import sim


def test_expert_solves_every_task():
    for t in sim.TASKS.values():
        g = torch.Generator().manual_seed(0)
        _, err = sim.rollout(t, sim.expert_policy(t), 512, 300, generator=g)
        assert err.max() < 0.01, (t.name, err.max())


def test_pendulum_falls_without_control():
    _, err = sim.rollout(sim.PENDULUM, lambda o: torch.zeros_like(o[..., :1]), 64, 300, generator=torch.Generator().manual_seed(0))
    assert (err > 1.0).float().mean() > 0.9


def test_batched_step_equals_single_env_steps():
    t = sim.ARM
    q, qd, target = sim.reset(t, 8, generator=torch.Generator().manual_seed(1))
    u = torch.randn(8, t.n) * 20
    bq, bqd = sim.step(t, q, qd, u)
    for i in range(8):
        sq, sqd = sim.step(t, q[i : i + 1], qd[i : i + 1], u[i : i + 1])
        assert torch.equal(sq[0], bq[i]) and torch.equal(sqd[0], bqd[i])


def test_torque_beyond_limit_is_clipped():
    t = sim.ARM
    q, qd = torch.zeros(1, 3), torch.zeros(1, 3)
    umax = torch.tensor(t.umax)
    assert torch.equal(sim.step(t, q, qd, umax * 10)[1], sim.step(t, q, qd, umax)[1])


@settings(max_examples=50, deadline=None)
@given(st.lists(st.floats(-50, 50), min_size=6, max_size=6))
def test_expert_action_is_normalised(x):
    o = torch.tensor([x], dtype=torch.float32)
    a = sim.expert_policy(sim.ARM)(o)
    assert a.abs().max() <= 1 and torch.isfinite(a).all()
