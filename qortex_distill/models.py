"""Parent (wide residual multi-task Gaussian MLP) and student (tiny tanh MLP) policies; the student's exact shape is what Rust executes."""
import torch
from torch import nn

from .sim import TASKS

OBS_PAD, ACT_PAD = 6, 3
TASK_INDEX = {name: i for i, name in enumerate(TASKS)}


def parent_input(task: str, o: torch.Tensor) -> torch.Tensor:
    """Zero-pad obs to OBS_PAD and append a one-hot task id so one parent serves every robot."""
    pad = o.new_zeros(*o.shape[:-1], OBS_PAD - o.shape[-1])
    hot = o.new_zeros(*o.shape[:-1], len(TASKS))
    hot[..., TASK_INDEX[task]] = 1
    return torch.cat([o, pad, hot], -1)


class Parent(nn.Module):
    def __init__(self, width: int, depth: int):
        super().__init__()
        self.inp = nn.Linear(OBS_PAD + len(TASKS), width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, 2 * ACT_PAD)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        mean, log_std = self.out(self.norm(h)).chunk(2, -1)
        return mean, log_std.clamp(-7, 1)

    def act(self, task: str, o: torch.Tensor):
        """Mean and log-std of the normalised action for one task, cast to fp32 even under bf16 autocast."""
        n = TASKS[task].n
        mean, log_std = self(parent_input(task, o))
        return mean[..., :n].float(), log_std[..., :n].float()


class Student(nn.Module):
    """obs (2n) -> tanh MLP -> normalised torque mean (n); state-independent log-std for the KL term."""

    def __init__(self, n: int, hidden=(64, 64)):
        super().__init__()
        dims, layers = (2 * n, *hidden), []
        for a, b in zip(dims, dims[1:]):
            layers += [nn.Linear(a, b), nn.Tanh()]
        self.net = nn.Sequential(*layers, nn.Linear(dims[-1], n))
        self.log_std = nn.Parameter(torch.full((n,), -2.0))

    def forward(self, o):
        mean = self.net(o)
        return mean, self.log_std.expand_as(mean)
