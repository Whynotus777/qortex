"""Parent training plus DAgger distillation (KL + action MSE) in batched sim, with bf16 autocast and torch.compile on CUDA so the 5090 stays saturated."""
from contextlib import nullcontext
from dataclasses import dataclass, asdict
from pathlib import Path

import torch

from . import sim
from .models import Parent, Student, parent_input


@dataclass
class Config:
    width: int
    depth: int
    parent_steps: int
    parent_batch: int
    hidden: tuple
    dagger_iters: int
    dagger_envs: int
    rollout_steps: int
    student_epochs: int
    student_batch: int
    max_states: int
    lr: float = 1e-3
    compile: bool = True
    seed: int = 0


PRESETS = {
    "cpu": Config(128, 2, 1500, 1024, (64, 64), 4, 64, 300, 3, 512, 200_000),
    # ~68M-parameter parent, 65k-state batches: sized for 32 GB in bf16; time per run is not yet measured.
    "rtx5090": Config(2048, 8, 20_000, 65_536, (64, 64), 10, 16_384, 300, 4, 65_536, 4_000_000),
}


def gaussian_kl(mp, lp, mq, lq):
    """KL(p || q) for diagonal Gaussians given means and log-stds, summed over action dims."""
    return (lq - lp + (torch.exp(2 * lp) + (mp - mq) ** 2) / (2 * torch.exp(2 * lq)) - 0.5).sum(-1)


def distill_loss(s_mean, s_log_std, t_mean, t_log_std, mse_weight=1.0):
    return gaussian_kl(t_mean, t_log_std, s_mean, s_log_std).mean() + mse_weight * ((s_mean - t_mean) ** 2).sum(-1).mean()


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def sample_states(t: sim.Task, batch: int, device, generator=None):
    """Uniform states over 1.5x the start box, so the parent is accurate beyond where rollouts begin."""
    def u(scale):
        return (torch.rand(batch, t.n, device=device, generator=generator) * 2 - 1) * scale
    return torch.cat([u(1.5 * t.init_q), u(3 * t.init_qd)], -1)


def train_parent(cfg: Config, device, log=print) -> Parent:
    """Gaussian NLL on expert labels across all tasks; returns the parent (uncompiled module)."""
    parent = Parent(cfg.width, cfg.depth).to(device)
    model = torch.compile(parent) if cfg.compile and device.type == "cuda" else parent
    opt = torch.optim.AdamW(parent.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.parent_steps)
    for i in range(cfg.parent_steps):
        loss = 0.0
        for name, t in sim.TASKS.items():
            o = sample_states(t, cfg.parent_batch, device)
            y = sim.expert_policy(t)(o)
            with autocast(device):
                mean, log_std = model(parent_input(name, o))
            mean, log_std = mean[..., : t.n].float(), log_std[..., : t.n].float()
            loss = loss + (0.5 * ((y - mean) / log_std.exp()) ** 2 + log_std).sum(-1).mean() + ((y - mean) ** 2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % max(1, cfg.parent_steps // 10) == 0 or i == cfg.parent_steps - 1:
            log(f"parent step {i} loss {loss.item():.4f}")
    return parent.eval()


def teacher_fn(parent: Parent, task: str, device):
    def pi(o):
        with torch.no_grad(), autocast(device):
            return parent.act(task, o)
    return pi


def evaluate(t: sim.Task, policy, batch=256, steps=300, device="cpu", seed=123, tol=0.05):
    """Closed-loop success rate (final max joint error < tol) on a fixed held-out start set."""
    g = torch.Generator(device=device).manual_seed(seed)
    _, err = sim.rollout(t, policy, batch, steps, device, g)
    return {"success": (err < tol).float().mean().item(), "mean_final_err": err.mean().item()}


def dagger(cfg: Config, parent: Parent, task: str, device, ckpt: Path | None = None, log=print):
    """DAgger: roll out the beta-mixed student, label visited states with the parent, aggregate, refit. Resumes from ckpt."""
    t = sim.TASKS[task]
    teacher = teacher_fn(parent, task, device)
    student = Student(t.n, cfg.hidden).to(device)
    opt = torch.optim.Adam(student.parameters(), lr=cfg.lr)
    states = sim.rollout(t, lambda o: teacher(o)[0], cfg.dagger_envs, cfg.rollout_steps, device)[0].flatten(0, 1)
    history, start = [], 0
    if ckpt and ckpt.exists():
        s = torch.load(ckpt, map_location=device)
        student.load_state_dict(s["student"])
        opt.load_state_dict(s["opt"])
        states, history, start = s["states"], s["history"], s["iter"] + 1
        log(f"{task}: resumed at DAgger iter {start}")
    for it in range(start, cfg.dagger_iters):
        if it:
            beta = 0.5**it
            mix = torch.rand(cfg.dagger_envs, 1, device=device) < beta
            new = sim.rollout(t, lambda o: torch.where(mix, teacher(o)[0], student(o)[0]), cfg.dagger_envs, cfg.rollout_steps, device)[0]
            states = torch.cat([states, new.flatten(0, 1)])
            if len(states) > cfg.max_states:
                states = states[torch.randperm(len(states), device=device)[: cfg.max_states]]
        total, batches = 0.0, 0
        for _ in range(cfg.student_epochs):
            for idx in torch.randperm(len(states), device=device).split(cfg.student_batch):
                o = states[idx]
                tm, tl = teacher(o)
                loss = distill_loss(*student(o), tm, tl)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total, batches = total + loss.item(), batches + 1
        history.append({"iter": it, "loss": total / batches, "states": len(states), **evaluate(t, lambda o: student(o)[0], device=device)})
        log(f"{task} dagger {history[-1]}")
        if ckpt:
            torch.save({"student": student.state_dict(), "opt": opt.state_dict(), "states": states, "history": history, "iter": it, "config": asdict(cfg)}, ckpt)
    return student.eval(), history


@torch.no_grad()
def match_error(parent: Parent, student: Student, task: str, device, batch=4096, seed=7):
    """Max and mean |student - parent| action mean on held-out uniform states (normalised action units)."""
    g = torch.Generator(device=device).manual_seed(seed)
    o = sample_states(sim.TASKS[task], batch, device, g) / 1.5  # the start box, which no training batch was drawn from with this seed
    d = (student(o)[0] - teacher_fn(parent, task, device)(o)[0]).abs()
    return {"max": d.max().item(), "mean": d.mean().item()}
