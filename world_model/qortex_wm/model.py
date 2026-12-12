"""Latent world model (obs encoder, residual tanh-MLP latent transition, decoder, reward head) trained on multi-step imagined rollouts, so predictions stay accurate across the whole planning horizon instead of one step."""
import torch
from torch import nn
from torch.nn import functional as F


def mlp(inp, hidden, out, depth=2):
    layers, width = [], inp
    for _ in range(depth):
        layers += [nn.Linear(width, hidden), nn.Tanh()]
        width = hidden
    return nn.Sequential(*layers, nn.Linear(width, out))


class WorldModel(nn.Module):
    def __init__(self, obs_dim, act_dim, z_dim=32, hidden=256):
        super().__init__()
        self.obs_dim, self.act_dim, self.z_dim = obs_dim, act_dim, z_dim
        self.encoder = mlp(obs_dim, hidden, z_dim)
        self.decoder = mlp(z_dim, hidden, obs_dim)
        self.transition = mlp(z_dim + act_dim, hidden, z_dim)
        self.reward = mlp(z_dim + act_dim, hidden, 1)
        for name, dim in (("obs_mu", obs_dim), ("obs_sd", obs_dim), ("rew_mu", 1), ("rew_sd", 1)):
            self.register_buffer(name, torch.zeros(dim) if name.endswith("mu") else torch.ones(dim))

    def set_normalization(self, obs, rew):
        self.obs_mu.copy_(obs.reshape(-1, self.obs_dim).mean(0))
        self.obs_sd.copy_(obs.reshape(-1, self.obs_dim).std(0).clamp_min(1e-3))
        self.rew_mu.fill_(rew.mean().item()), self.rew_sd.fill_(rew.std().clamp_min(1e-3).item())

    def encode(self, obs):
        return self.encoder((obs - self.obs_mu) / self.obs_sd)

    def decode(self, z):
        return self.decoder(z) * self.obs_sd + self.obs_mu

    def step(self, z, a):
        """One latent step: returns (next latent, predicted reward of taking a in z)."""
        za = torch.cat([z, a], -1)
        return z + self.transition(za), self.reward(za).squeeze(-1) * self.rew_sd + self.rew_mu

    def imagine(self, z, actions):
        """Roll latents through actions [B,H,A]; returns latents [B,H,Z] after each step and rewards [B,H]."""
        zs, rs = [], []
        for t in range(actions.shape[1]):
            z, r = self.step(z, actions[:, t])
            zs.append(z), rs.append(r)
        return torch.stack(zs, 1), torch.stack(rs, 1)

    def predict_obs(self, obs0, actions):
        return self.decode(self.imagine(self.encode(obs0), actions)[0])

    def loss(self, obs, act, rew):
        """Multi-step loss on windows obs [B,H+1,D], act [B,H,A], rew [B,H]; all terms in normalized units."""
        obs_n = (obs - self.obs_mu) / self.obs_sd
        z_enc = self.encoder(obs_n)
        z_img, r_img = self.imagine(z_enc[:, 0], act)
        terms = {
            "recon": F.mse_loss(self.decoder(z_enc), obs_n),
            "predict": F.mse_loss(self.decoder(z_img), obs_n[:, 1:]),
            "latent": F.mse_loss(z_img, z_enc[:, 1:].detach()),
            "reward": F.mse_loss((r_img - rew) / self.rew_sd, torch.zeros_like(rew)),
        }
        return sum(terms.values()), terms
