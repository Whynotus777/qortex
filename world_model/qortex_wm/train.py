"""Collects random-action rollouts from a batched sim and fits the world model with bf16 autocast and torch.compile on CUDA, so one script trains small on CPU in tests and at full batch on an RTX 5090."""
import argparse
import time
from dataclasses import asdict, dataclass

import torch

from .model import WorldModel
from .sims import SIMS, collect


@dataclass
class Config:
    env: str = "pendulum"
    n_envs: int = 256
    episode: int = 200
    horizon: int = 10
    batch: int = 512
    steps: int = 2000
    lr: float = 1e-3
    z_dim: int = 32
    hidden: int = 256
    seed: int = 0
    compile: bool = False


# ASSUMPTION: sized for 32 GB by arithmetic (8192 x 16-step windows of 1024-wide MLPs is well under 4 GB of
# activations in bf16), not yet measured on a 5090.
PRESETS = {"cpu": Config(), "5090": Config(n_envs=4096, batch=8192, horizon=16, hidden=1024, steps=20000, compile=True)}


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sample_windows(data, horizon, batch, gen):
    obs, act, rew = data
    n, t = act.shape[:2]
    env = torch.randint(n, (batch,), generator=gen, device=obs.device)
    start = torch.randint(t - horizon + 1, (batch,), generator=gen, device=obs.device)
    idx = start[:, None] + torch.arange(horizon + 1, device=obs.device)
    return obs[env[:, None], idx], act[env[:, None], idx[:, :-1]], rew[env[:, None], idx[:, :-1]]


def train(cfg, device=None, log_every=0):
    """Returns (model in eval mode, training data, final loss terms, steps per second)."""
    device = device or default_device()
    torch.manual_seed(cfg.seed)
    sim = SIMS[cfg.env](cfg.n_envs, device, cfg.seed)
    data = collect(sim, cfg.episode)
    model = WorldModel(sim.obs_dim, sim.act_dim, cfg.z_dim, cfg.hidden).to(device)
    model.set_normalization(data[0], data[2])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    loss_fn = torch.compile(model.loss) if cfg.compile and device.type == "cuda" else model.loss
    gen = torch.Generator(device=device).manual_seed(cfg.seed + 1)
    start = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, terms = loss_fn(*sample_windows(data, cfg.horizon, cfg.batch, gen))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step(), sched.step()
        if log_every and step % log_every == 0:
            print(f"step {step} " + " ".join(f"{k}={v.item():.4f}" for k, v in terms.items()), flush=True)
    rate = cfg.steps / (time.perf_counter() - start)
    return model.eval(), data, {k: v.item() for k, v in terms.items()}, rate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=PRESETS, default="cpu")
    p.add_argument("--env", choices=SIMS)
    p.add_argument("--steps", type=int)
    p.add_argument("--out", help="write the .qwm export for the Rust crate here")
    args = p.parse_args()
    cfg = Config(**{**asdict(PRESETS[args.preset]), **{k: v for k, v in (("env", args.env), ("steps", args.steps)) if v}})
    model, _, terms, rate = train(cfg, log_every=max(cfg.steps // 10, 1))
    print(f"device={default_device()} {cfg} steps/s={rate:.1f} final={terms}")
    torch.save(model.state_dict(), f"wm_{cfg.env}.pt")
    if args.out:
        from .export import write_qwm

        write_qwm(model, args.out)


if __name__ == "__main__":
    main()
