"""Writes the latent transition and reward MLPs as a flat little-endian .qwm file (reward denormalization folded into the last layer), plus parity fixtures, so the Rust crate loads them with no parser dependencies.

Format: b"QWM1", u32 z_dim, u32 a_dim, then two MLPs (transition, reward). Each MLP is u32 n_layers and per
layer u32 in, u32 out, f32 W[out*in] row-major, f32 b[out]; hidden layers use tanh, the last is linear.
The transition is residual: z' = z + T([z, a]); reward r = R([z, a]).
Fixture: b"QWF1", u32 horizon, f32 z0[z_dim], actions[H*a_dim], latents[H*z_dim], rewards[H].
"""
import argparse
import struct

import numpy as np
import torch

from .model import WorldModel


def _linears(seq):
    return [m for m in seq if isinstance(m, torch.nn.Linear)]


def _layers(linears, out_scale=1.0, out_shift=0.0):
    blobs = []
    for i, lin in enumerate(linears):
        w, b = lin.weight.detach().double().cpu(), lin.bias.detach().double().cpu()
        if i == len(linears) - 1:
            w, b = w * out_scale, b * out_scale + out_shift
        blobs.append(struct.pack("<II", lin.in_features, lin.out_features) + w.float().numpy().tobytes() + b.float().numpy().tobytes())
    return struct.pack("<I", len(blobs)) + b"".join(blobs)


def write_qwm(model, path):
    rew_sd, rew_mu = model.rew_sd.item(), model.rew_mu.item()
    blob = b"QWM1" + struct.pack("<II", model.z_dim, model.act_dim)
    blob += _layers(_linears(model.transition)) + _layers(_linears(model.reward), rew_sd, rew_mu)
    with open(path, "wb") as f:
        f.write(blob)


@torch.no_grad()
def write_fixture(model, path, horizon=20, seed=0):
    """Saves a reference rollout computed in float32 torch on CPU; returns (latents, rewards)."""
    model = model.float().cpu()
    gen = torch.Generator().manual_seed(seed)
    z0 = torch.randn(1, model.z_dim, generator=gen)
    actions = torch.rand(1, horizon, model.act_dim, generator=gen) * 2 - 1
    zs, rs = model.imagine(z0, actions)
    arrays = [z0, actions, zs, rs]
    with open(path, "wb") as f:
        f.write(b"QWF1" + struct.pack("<I", horizon) + b"".join(np.ascontiguousarray(x.numpy(), "<f4").tobytes() for x in arrays))
    return zs[0], rs[0]


def main():
    p = argparse.ArgumentParser(description="Regenerate the Rust crate's committed parity fixtures.")
    p.add_argument("dir")
    args = p.parse_args()
    torch.manual_seed(7)
    model = WorldModel(obs_dim=3, act_dim=2, z_dim=16, hidden=64)
    model.rew_mu.fill_(-3.0), model.rew_sd.fill_(2.5)
    write_qwm(model, f"{args.dir}/parity.qwm")
    write_fixture(model, f"{args.dir}/parity.qwf")


if __name__ == "__main__":
    main()
