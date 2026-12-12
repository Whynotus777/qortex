"""MPPI in the world model's latent space that scores thousands of imagined action sequences per env in one batched pass, so control needs no sim access at plan time."""
import torch


class LatentMPPI:
    def __init__(self, model, n_envs, horizon=15, samples=256, iters=3, noise=0.5, temperature=0.1, seed=0):
        self.model, self.h, self.n, self.iters, self.noise, self.temp = model, horizon, samples, iters, noise, temperature
        device = model.obs_mu.device
        self.mean = torch.zeros(n_envs, horizon, model.act_dim, device=device)
        self.gen = torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def act(self, obs):
        e, (h, a_dim, z_dim) = obs.shape[0], (self.h, self.model.act_dim, self.model.z_dim)
        z = self.model.encode(obs)[:, None].expand(e, self.n, z_dim).reshape(e * self.n, z_dim)
        for _ in range(self.iters):
            eps = torch.randn(e, self.n, h, a_dim, generator=self.gen, device=obs.device) * self.noise
            seqs = (self.mean[:, None] + eps).clamp(-1, 1)
            ret = self.model.imagine(z, seqs.reshape(-1, h, a_dim))[1].sum(-1).view(e, self.n)
            # Temperature is relative to each env's return spread, so one setting works across reward scales.
            w = torch.softmax((ret - ret.amax(1, keepdim=True)) / (self.temp * ret.std(1, keepdim=True) + 1e-6), 1)
            self.mean = (w[..., None, None] * seqs).sum(1)
        action = self.mean[:, 0].clone()
        self.mean = torch.cat([self.mean[:, 1:], torch.zeros_like(self.mean[:, :1])], 1)
        return action


@torch.no_grad()
def episode_return(sim, policy, steps):
    """Mean undiscounted return over the sim's envs when acting with policy(obs) in the real sim."""
    obs, total = sim.reset(), torch.zeros(sim.n, device=sim.device)
    for _ in range(steps):
        obs, r = sim.step(policy(obs))
        total += r
    return total.mean().item()


def random_policy(sim):
    return lambda obs: 2 * torch.rand(sim.n, sim.act_dim, generator=sim.gen, device=sim.device) - 1
