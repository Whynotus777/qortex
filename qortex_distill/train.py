"""CLI that runs the full pipeline (parent, DAgger students, export, metrics) on CUDA when present, so one command produces Rust-ready students on the 5090."""
import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from . import distill, export, sim


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=distill.PRESETS, default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/cpu"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-compile", action="store_true")
    a = p.parse_args(argv)
    cfg = replace(distill.PRESETS[a.preset], compile=not a.no_compile)
    device = torch.device(a.device)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    a.out.mkdir(parents=True, exist_ok=True)
    metrics = {"preset": a.preset, "device": str(device), "config": asdict(cfg)}
    if device.type == "cuda":
        metrics["gpu"] = torch.cuda.get_device_name(device)

    t0 = time.perf_counter()
    ckpt = a.out / "parent.pt"
    if ckpt.exists():
        parent = distill.Parent(cfg.width, cfg.depth).to(device)
        parent.load_state_dict(torch.load(ckpt, map_location=device))
        parent.eval()
    else:
        parent = distill.train_parent(cfg, device)
        torch.save(parent.state_dict(), ckpt)
    metrics["parent_seconds"] = time.perf_counter() - t0
    metrics["parent_params"] = sum(x.numel() for x in parent.parameters())

    for task, t in sim.TASKS.items():
        t1 = time.perf_counter()
        student, history = distill.dagger(cfg, parent, task, device, a.out / f"student_{task}.pt")
        student = student.cpu().float()
        export.save(student, task, a.out / "students" / f"{task}.json")
        export.reference_vectors(student, task, a.out / "students" / f"{task}.vectors.json")
        metrics[task] = {
            "dagger": history,
            "seconds": time.perf_counter() - t1,
            "student_params": sum(x.numel() for x in student.net.parameters()),
            "match_vs_parent": distill.match_error(parent, student.to(device), task, device),
            "eval_expert": distill.evaluate(t, sim.expert_policy(t), device=device),
            "eval_parent": distill.evaluate(t, lambda o: distill.teacher_fn(parent, task, device)(o)[0], device=device),
            "eval_student": distill.evaluate(t, lambda o: student(o)[0], device=device),
        }
    (a.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "config"}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
