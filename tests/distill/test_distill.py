"""Distillation checks: KL is a proper divergence, loss falls across DAgger, students match the parent off-distribution and still close the loop, and checkpoints resume."""
from dataclasses import replace

import torch
from hypothesis import given, settings, strategies as st

from qortex_distill import distill, sim
from conftest import CFG


@settings(max_examples=50, deadline=None)
@given(st.lists(st.floats(-3, 3), min_size=4, max_size=4))
def test_kl_is_nonnegative_and_zero_iff_equal(v):
    mp, lp, mq, lq = (torch.tensor([x]) for x in v)
    kl = distill.gaussian_kl(mp, lp, mq, lq)
    assert kl.item() >= -1e-6
    assert distill.gaussian_kl(mp, lp, mp, lp).abs().item() < 1e-6


def test_parent_imitates_expert(parent):
    for name, t in sim.TASKS.items():
        o = distill.sample_states(t, 2048, torch.device("cpu"), torch.Generator().manual_seed(3))
        mean, _ = distill.teacher_fn(parent, name, torch.device("cpu"))(o)
        assert (mean - sim.expert_policy(t)(o)).abs().mean() < 0.05, name


def test_distillation_loss_decreases(students):
    for task, (_, history) in students.items():
        assert history[-1]["loss"] < history[0]["loss"], (task, [h["loss"] for h in history])
        assert [h["states"] for h in history] == sorted({h["states"] for h in history}), "DAgger must aggregate"


def test_student_matches_parent_on_held_out_states(parent, students):
    for task, (student, _) in students.items():
        err = distill.match_error(parent, student, task, torch.device("cpu"))
        assert err["mean"] < 0.05 and err["max"] < 0.5, (task, err)


def test_student_closes_the_loop(students):
    for task, (student, _) in students.items():
        r = distill.evaluate(sim.TASKS[task], lambda o: student(o)[0], seed=999)
        assert r["success"] >= 0.95, (task, r)


def test_dagger_resumes_from_checkpoint(parent, tmp_path):
    cfg = replace(CFG, dagger_iters=1, dagger_envs=16, rollout_steps=20, student_epochs=1)
    ckpt = tmp_path / "s.pt"
    _, h1 = distill.dagger(cfg, parent, "pendulum", torch.device("cpu"), ckpt, log=lambda *_: None)
    _, h2 = distill.dagger(replace(cfg, dagger_iters=2), parent, "pendulum", torch.device("cpu"), ckpt, log=lambda *_: None)
    assert h2[0] == h1[0] and [h["iter"] for h in h2] == [0, 1]
