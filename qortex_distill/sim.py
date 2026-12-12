"""Batched torch joint-space sims (inverted pendulum, 3-joint arm) with an analytic expert, so thousands of rollouts run as one tensor op on GPU.

ASSUMPTIONS: masses, inertias, damping and torque limits are illustrative, not measured hardware values.
The Rust crate (qortex-rs/src/sim.rs) implements the identical dynamics and integrator.
"""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Task:
    name: str
    n: int  # joints; observation = [target - q, qd] (2n), action = n torques
    inertia: tuple
    damping: float
    umax: tuple
    gravity: float  # pendulum: qdd += gravity * sin(q) with q measured from upright
    init_q: float  # initial |target - q| range (rad)
    init_qd: float
    dt: float = 0.01
    kp: float = 25.0
    kd: float = 10.0


PENDULUM = Task("pendulum", 1, (1.0,), 0.1, (30.0,), 9.81, 0.6, 1.0)
ARM = Task("arm", 3, (0.5, 0.3, 0.1), 0.5, (15.0, 10.0, 5.0), 0.0, 1.0, 1.0)
TASKS = {t.name: t for t in (PENDULUM, ARM)}


def _vec(t: Task, field: str, like: torch.Tensor) -> torch.Tensor:
    return torch.tensor(getattr(t, field), dtype=like.dtype, device=like.device)


def step(t: Task, q, qd, u):
    """Semi-implicit Euler: qdd = g*sin(q) + u/I - b*qd, torques clipped to umax."""
    umax = _vec(t, "umax", q)
    u = torch.maximum(torch.minimum(u, umax), -umax)
    qdd = t.gravity * torch.sin(q) + u / _vec(t, "inertia", q) - t.damping * qd
    qd = qd + t.dt * qdd
    return q + t.dt * qd, qd


def expert(t: Task, q, qd, target):
    """Feedback-linearising PD with tanh saturation; returns torques normalised to [-1, 1]."""
    umax = _vec(t, "umax", q)
    a = t.kp * (target - q) - t.kd * qd
    u = _vec(t, "inertia", q) * (a - t.gravity * torch.sin(q) + t.damping * qd)
    return torch.tanh(u / umax)


def obs(q, qd, target):
    return torch.cat([target - q, qd], dim=-1)


def reset(t: Task, batch: int, device="cpu", generator=None):
    """Random start states and targets (pendulum target is always upright, q = 0)."""
    def u(scale):
        return (torch.rand(batch, t.n, generator=generator, device=device) * 2 - 1) * scale
    target = torch.zeros(batch, t.n, device=device) if t.gravity else u(1.0)
    return target - u(t.init_q), u(t.init_qd), target


@torch.no_grad()
def rollout(t: Task, policy, batch: int, steps: int, device="cpu", generator=None):
    """Run policy(obs) -> normalised action for steps; returns visited obs (steps, B, 2n) and final |error|."""
    q, qd, target = reset(t, batch, device, generator)
    umax = _vec(t, "umax", q)
    seen = []
    for _ in range(steps):
        o = obs(q, qd, target)
        seen.append(o)
        q, qd = step(t, q, qd, policy(o).clamp(-1, 1) * umax)
    return torch.stack(seen), (target - q).abs().amax(-1)


def expert_policy(t: Task):
    """Expert as an obs -> action function: exact because absolute q enters only via gravity, and gravity tasks target q = 0."""
    def pi(o):
        err, qd = o[..., : t.n], o[..., t.n :]
        # dynamics depend on absolute q only through gravity, and the pendulum target is 0, so q = -err.
        return expert(t, -err, qd, torch.zeros_like(err))
    return pi
