"""Batched torch pendulum and two-link reacher sims that step every env in one tensor op, so data collection and plan evaluation scale to thousands of envs on a GPU.

ASSUMPTIONS: pendulum constants follow Gymnasium Pendulum-v1 (g=10, m=1, l=1, dt=0.05, max torque 2,
https://gymnasium.farama.org/environments/classic_control/pendulum/); the reacher is a simplified planar
arm with unit links, unit decoupled joint inertia and viscous damping, not a calibrated robot model.
Actions are normalized to [-1, 1] in both sims.
"""
import math

import torch


class _Sim:
    def __init__(self, n, device="cpu", seed=0):
        self.n, self.device = n, torch.device(device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.reset()

    def _uniform(self, lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, generator=self.gen, device=self.device)


class Pendulum(_Sim):
    """Torque-limited pendulum swing-up; theta=0 is upright, obs = (cos, sin, theta_dot)."""

    obs_dim, act_dim = 3, 1
    dt, g, m, l, max_u, max_speed = 0.05, 10.0, 1.0, 1.0, 2.0, 8.0

    def reset(self):
        self.th = self._uniform(-math.pi, math.pi, self.n)
        self.thd = self._uniform(-1.0, 1.0, self.n)
        return self.obs()

    def obs(self):
        return torch.stack([self.th.cos(), self.th.sin(), self.thd], -1)

    def step(self, a):
        u = a[:, 0].clamp(-1, 1) * self.max_u
        th_wrapped = torch.atan2(self.th.sin(), self.th.cos())
        r = -(th_wrapped**2 + 0.1 * self.thd**2 + 0.001 * u**2)
        acc = 3 * self.g / (2 * self.l) * self.th.sin() + 3 / (self.m * self.l**2) * u
        self.thd = (self.thd + acc * self.dt).clamp(-self.max_speed, self.max_speed)
        self.th = self.th + self.thd * self.dt
        return self.obs(), r


class Reacher(_Sim):
    """Planar two-link arm reaching a random target; obs = (cos q, sin q, q_dot, target_xy)."""

    obs_dim, act_dim = 8, 2
    dt, gain, damping, max_speed = 0.05, 5.0, 1.0, 10.0

    def reset(self):
        self.q = self._uniform(-math.pi, math.pi, self.n, 2)
        self.qd = torch.zeros(self.n, 2, device=self.device)
        radius, angle = self._uniform(0.3, 1.9, self.n), self._uniform(-math.pi, math.pi, self.n)
        self.target = torch.stack([radius * angle.cos(), radius * angle.sin()], -1)
        return self.obs()

    def ee(self):
        q1, q12 = self.q[:, 0], self.q.sum(-1)
        return torch.stack([q1.cos() + q12.cos(), q1.sin() + q12.sin()], -1)

    def obs(self):
        return torch.cat([self.q.cos(), self.q.sin(), self.qd, self.target], -1)

    def step(self, a):
        a = a.clamp(-1, 1)
        r = -(self.ee() - self.target).norm(dim=-1) - 0.01 * (a**2).sum(-1)
        acc = self.gain * a - self.damping * self.qd
        self.qd = (self.qd + acc * self.dt).clamp(-self.max_speed, self.max_speed)
        self.q = self.q + self.qd * self.dt
        return self.obs(), r


SIMS = {"pendulum": Pendulum, "reacher": Reacher}


@torch.no_grad()
def collect(sim, steps, smooth=0.8):
    """Roll out temporally correlated random actions; returns obs [N,T+1,D], act [N,T,A], rew [N,T]."""
    obs, acts, rews = [sim.reset()], [], []
    a = torch.zeros(sim.n, sim.act_dim, device=sim.device)
    for _ in range(steps):
        noise = torch.randn(a.shape, generator=sim.gen, device=sim.device)
        a = (smooth * a + math.sqrt(1 - smooth**2) * noise).clamp(-1, 1)
        o, r = sim.step(a)
        obs.append(o), acts.append(a), rews.append(r)
    return torch.stack(obs, 1), torch.stack(acts, 1), torch.stack(rews, 1)
