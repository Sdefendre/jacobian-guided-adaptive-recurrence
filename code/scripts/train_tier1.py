#!/usr/bin/env python3
"""Tier 1 synthetic variable-depth training & ablation harness for JGAR.

Runs reproducible multi-seed comparisons across JGAR variants and mandatory
controls (especially `residual_only` and `random_probe`) on:
  - parity         : Variable-Density Binary Parity
  - carry_add      : Multi-Digit Addition stratified by carry-chain length
  - pointer_chase  : Iterative k-Hop Pointer Chasing

Logs in-distribution accuracy, out-of-distribution (OOD) depth extrapolation,
mean halting steps, probe-inclusive wall-clock latency, and Spearman rank
correlation rho(E[T|x], d*(x)) to test Hypotheses H1-H4 from Section 6.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Ensure `code/` is importable when invoked as `python code/scripts/train_tier1.py`
_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from jgar.tasks import (  # noqa: E402
    SyntheticExample,
    generate_carry_addition_dataset,
    generate_parity_dataset,
    generate_pointer_chasing_dataset,
)

ALL_MODES = (
    "fixed",
    "pondernet",
    "residual_only",
    "random_probe",
    "jgar_dir",
    "jgar_hutch",
    "jgar_full",
    "jgar_fd",
)


def _average_ranks(values: Sequence[float]) -> List[float]:
    """Compute average 1-based ranks handling ties (pure Python, no scipy)."""
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman rank correlation coefficient rho(xs, ys).

    Returns 0.0 when either input vector is constant (zero variance).
    """
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return num / (den_x * den_y)


def build_task_splits(
    task: str,
    train_size: int,
    eval_size: int,
    seed: int,
) -> Tuple[List[SyntheticExample], List[SyntheticExample], List[SyntheticExample], int, int, int]:
    """Return (train, id_eval, ood_eval, vocab_size, num_classes, max_seq_len)."""
    if task == "parity":
        seq_len = 24
        train = generate_parity_dataset(train_size, seq_len=seq_len, min_active_bits=1, max_active_bits=12, seed=seed)
        id_eval = generate_parity_dataset(eval_size, seq_len=seq_len, min_active_bits=1, max_active_bits=12, seed=seed + 1000)
        ood_eval = generate_parity_dataset(eval_size, seq_len=seq_len, min_active_bits=13, max_active_bits=22, seed=seed + 2000)
        return train, id_eval, ood_eval, 4, 2, seq_len

    if task == "carry_add":
        num_digits = 8
        train = generate_carry_addition_dataset(train_size, num_digits=num_digits, target_carry_min=0, target_carry_max=4, seed=seed)
        id_eval = generate_carry_addition_dataset(eval_size, num_digits=num_digits, target_carry_min=0, target_carry_max=4, seed=seed + 1000)
        ood_eval = generate_carry_addition_dataset(eval_size, num_digits=num_digits, target_carry_min=5, target_carry_max=8, seed=seed + 2000)
        return train, id_eval, ood_eval, 12, 2, 2 * num_digits + 1

    if task == "pointer_chase":
        num_nodes = 8
        train = generate_pointer_chasing_dataset(train_size, num_nodes=num_nodes, min_hops=1, max_hops=4, seed=seed)
        id_eval = generate_pointer_chasing_dataset(eval_size, num_nodes=num_nodes, min_hops=1, max_hops=4, seed=seed + 1000)
        ood_eval = generate_pointer_chasing_dataset(eval_size, num_nodes=num_nodes, min_hops=5, max_hops=8, seed=seed + 2000)
        return train, id_eval, ood_eval, num_nodes + 10, num_nodes, num_nodes + 3

    raise ValueError(f"Unknown task: {task}")


def kl_beta_schedule(
    step: int,
    steps_per_epoch: int,
    kl_beta: float,
    warmup_epochs: float = 0.0,
    delay_epochs: float = 0.0,
) -> float:
    """Effective KL weight at optimizer step ``step`` (0-based) under a warmup schedule.

    - ``delay_epochs`` (D): hold the KL / compute penalty at exactly 0 for the first D epochs
      ("pretrain-then-halt").
    - ``warmup_epochs`` (W): then ramp it linearly per optimizer step from 0 to ``kl_beta``
      over the next W epochs, and hold ``kl_beta`` afterwards.

    With D = W = 0 (the default) this always returns ``kl_beta`` (no warmup).
    """
    if warmup_epochs <= 0.0 and delay_epochs <= 0.0:
        return kl_beta
    progress = step / float(max(1, steps_per_epoch))  # epochs elapsed at the start of this step
    if progress < delay_epochs:
        return 0.0
    if warmup_epochs <= 0.0:
        return kl_beta
    return kl_beta * min(1.0, (progress - delay_epochs) / warmup_epochs)


def kl_warmup_enabled(warmup_epochs: float, delay_epochs: float) -> bool:
    return warmup_epochs > 0.0 or delay_epochs > 0.0


def resolve_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_single_experiment(
    task: str,
    mode: str,
    seed: int,
    epochs: int,
    train_size: int,
    eval_size: int,
    batch_size: int,
    lr: float,
    d_model: int,
    n_heads: int,
    max_steps: int,
    ood_max_steps: int,
    probe_cadence: int,
    hutchinson_probes: int,
    detach_diagnostics: bool,
    kl_beta: float,
    prior_lambda: float,
    device_str: str,
    kl_warmup_epochs: float = 0.0,
    kl_warmup_delay_epochs: float = 0.0,
    task_loss: str = "halt",
    uniform_weight: float = 1.0,
    controller_type: str = "concat",
) -> Dict[str, object]:
    """Train and evaluate one (task, mode, seed) configuration."""
    import torch
    from jgar.model import JGARConfig, JGARTransformer, compute_jgar_loss

    torch.manual_seed(seed)
    device = torch.device(resolve_device(device_str))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    train_data, id_data, ood_data, vocab_size, num_classes, seq_len = build_task_splits(
        task=task,
        train_size=train_size,
        eval_size=eval_size,
        seed=seed,
    )

    cfg = JGARConfig(
        vocab_size=vocab_size,
        num_classes=num_classes,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=2 * d_model,
        max_seq_len=seq_len,
        max_steps=max_steps,
        mode=mode,  # type: ignore[arg-type]
        controller_type=controller_type,  # type: ignore[arg-type]
        probe_cadence=probe_cadence,
        hutchinson_probes=hutchinson_probes,
        detach_diagnostics=detach_diagnostics,
        kl_beta=kl_beta,
        prior_lambda=prior_lambda,
        pool="last" if task == "pointer_chase" else "mean",
        task_loss=task_loss,  # type: ignore[arg-type]
        uniform_weight=uniform_weight,
    )
    model = JGARTransformer(cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    def to_tensors(split: List[SyntheticExample]):
        toks = torch.tensor([ex["tokens"] for ex in split], dtype=torch.long)
        labels = torch.tensor([ex["label"] for ex in split], dtype=torch.long)
        depths = [ex["depth"] for ex in split]
        return toks, labels, depths

    tr_x, tr_y, _ = to_tensors(train_data)
    id_x, id_y, id_depths = to_tensors(id_data)
    ood_x, ood_y, ood_depths = to_tensors(ood_data)

    # Training loop
    use_warmup = kl_warmup_enabled(kl_warmup_epochs, kl_warmup_delay_epochs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_train_start = time.perf_counter()
    model.train()
    n_train = tr_x.shape[0]
    steps_per_epoch = (n_train + batch_size - 1) // batch_size
    global_step = 0
    train_log: List[Dict[str, float]] = []
    for epoch in range(epochs):
        perm = torch.randperm(n_train)
        epoch_sums = {"task_loss": 0.0, "halt_task_loss": 0.0, "uniform_task_loss": 0.0, "kl_loss": 0.0, "mean_steps": 0.0}
        epoch_batches = 0
        beta_first = beta_last = cfg.kl_beta
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx = tr_x[idx].to(device)
            by = tr_y[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(bx, max_steps=max_steps, early_stop=False)
            if use_warmup:
                cur_beta = kl_beta_schedule(
                    global_step, steps_per_epoch, cfg.kl_beta, kl_warmup_epochs, kl_warmup_delay_epochs
                )
                losses = compute_jgar_loss(out, by, cfg, kl_weight_override=cur_beta)
            else:
                cur_beta = cfg.kl_beta
                losses = compute_jgar_loss(out, by, cfg)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if epoch_batches == 0:
                beta_first = cur_beta
            beta_last = cur_beta
            for key in epoch_sums:
                epoch_sums[key] += float(losses[key].detach().item())
            epoch_batches += 1
            global_step += 1
        train_log.append(
            {
                "epoch": float(epoch),
                "kl_beta_start": beta_first,
                "kl_beta_end": beta_last,
                **{k: v / max(1, epoch_batches) for k, v in epoch_sums.items()},
            }
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - t_train_start
    peak_cuda_memory_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 3)
        if device.type == "cuda"
        else None
    )

    def evaluate(x_all, y_all, depths_all: List[int], eval_steps: int) -> Dict[str, object]:
        model.eval()
        correct = 0
        total = 0
        expected_steps_all: List[float] = []
        correct_flags: List[int] = []
        # Diagnostic only: correctness of each recurrent step's own readout (argmax of step_logits[:, t]),
        # independent of the halting distribution. Does not affect the headline accuracy.
        step_flags: List[List[int]] = []
        delta_means: List[List[float]] = []
        kappa_means: List[List[float]] = []
        rayleigh_means: List[List[float]] = []

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            for start in range(0, x_all.shape[0], batch_size):
                bx = x_all[start : start + batch_size].to(device)
                by = y_all[start : start + batch_size].to(device)
                # Note: torch.func.jvp works cleanly outside no_grad for probes when detached,
                # so enable grad locally only for the probe forward-mode AD compatibility.
                with torch.enable_grad():
                    out = model(bx, max_steps=eval_steps, early_stop=False)
                preds = out.final_logits.detach().argmax(dim=-1)
                matches = (preds == by)
                correct += int(matches.sum().item())
                total += int(by.numel())
                correct_flags.extend(matches.int().cpu().tolist())
                step_match = out.step_logits.detach().argmax(dim=-1) == by.unsqueeze(1)  # (B, T)
                step_flags.extend(step_match.int().cpu().tolist())
                expected_steps_all.extend(out.expected_steps.detach().cpu().tolist())
                delta_means.append([d.mean().item() for d in out.diagnostics["delta"]])
                kappa_means.append([k.mean().item() for k in out.diagnostics["kappa"]])
                rayleigh_means.append([r.mean().item() for r in out.diagnostics["rayleigh"]])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Per-depth stratification (accuracy & mean expected steps for each exact d*(x))
        by_depth: Dict[str, Dict[str, float]] = {}
        for d_val in sorted(set(depths_all)):
            idxs = [i for i, dv in enumerate(depths_all) if dv == d_val]
            by_depth[str(d_val)] = {
                "count": float(len(idxs)),
                "accuracy": sum(correct_flags[i] for i in idxs) / max(1, len(idxs)),
                "mean_steps": sum(expected_steps_all[i] for i in idxs) / max(1, len(idxs)),
                "step_accuracy": [
                    sum(step_flags[i][t] for i in idxs) / max(1, len(idxs)) for t in range(len(step_flags[0]))
                ]
                if step_flags
                else [],
            }

        # Average per-step trajectory across batches
        avg_delta = [sum(col) / len(col) for col in zip(*delta_means)] if delta_means else []
        avg_kappa = [sum(col) / len(col) for col in zip(*kappa_means)] if kappa_means else []
        avg_rayleigh = [sum(col) / len(col) for col in zip(*rayleigh_means)] if rayleigh_means else []

        return {
            "accuracy": correct / max(1, total),
            "mean_steps": sum(expected_steps_all) / max(1, len(expected_steps_all)),
            "depth_spearman": spearman_rank_corr(expected_steps_all, [float(d) for d in depths_all]),
            "eval_ms_per_example": elapsed_ms / max(1, total),
            "by_depth": by_depth,
            "step_accuracy": [
                sum(f[t] for f in step_flags) / max(1, len(step_flags)) for t in range(len(step_flags[0]))
            ]
            if step_flags
            else [],
            "trajectory_delta": avg_delta,
            "trajectory_kappa": avg_kappa,
            "trajectory_rayleigh": avg_rayleigh,
        }

    id_metrics = evaluate(id_x, id_y, id_depths, eval_steps=max_steps)
    ood_metrics = evaluate(ood_x, ood_y, ood_depths, eval_steps=ood_max_steps)

    return {
        "task": task,
        "mode": mode,
        "controller_type": controller_type,
        "seed": seed,
        "device": str(device),
        "params": param_count,
        "train_seconds": round(train_seconds, 3),
        "peak_cuda_memory_mb": peak_cuda_memory_mb,
        "config": asdict(cfg),
        "task_loss": {"type": task_loss, "uniform_weight": uniform_weight, "applies_to_fixed": False},
        "kl_schedule": {
            "kl_beta_final": cfg.kl_beta,
            "kl_warmup_epochs": kl_warmup_epochs,
            "kl_warmup_delay_epochs": kl_warmup_delay_epochs,
            "enabled": use_warmup,
        },
        "train_log": train_log,
        "id": id_metrics,
        "ood": ood_metrics,
    }


def _fmt_mean_std(vals: List[float], scale: float = 1.0, decimals: int = 2) -> str:
    scaled = [v * scale for v in vals]
    mean = statistics.mean(scaled)
    if len(scaled) < 2:
        return f"{mean:.{decimals}f}"
    std = statistics.stdev(scaled)
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def format_markdown_table(results: List[Dict[str, object]]) -> str:
    """Format multi-seed results as a GitHub-ready Markdown summary table."""
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in results:
        grouped.setdefault(str(row["mode"]), []).append(row)

    lines = [
        "| Mode | Params | ID Acc (%) | OOD Acc (%) | Mean Steps (ID) | Depth Spearman ρ (ID) | Eval ms / ex |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, rows in grouped.items():
        params = int(rows[0]["params"])  # type: ignore[arg-type]
        id_acc = [float(r["id"]["accuracy"]) for r in rows]  # type: ignore[index]
        ood_acc = [float(r["ood"]["accuracy"]) for r in rows]  # type: ignore[index]
        steps = [float(r["id"]["mean_steps"]) for r in rows]  # type: ignore[index]
        rho = [float(r["id"]["depth_spearman"]) for r in rows]  # type: ignore[index]
        ms = [float(r["id"]["eval_ms_per_example"]) for r in rows]  # type: ignore[index]
        lines.append(
            f"| `{mode}` | {params:,} | {_fmt_mean_std(id_acc, 100.0, 1)} | "
            f"{_fmt_mean_std(ood_acc, 100.0, 1)} | {_fmt_mean_std(steps, 1.0, 2)} | "
            f"{_fmt_mean_std(rho, 1.0, 3)} | {_fmt_mean_std(ms, 1.0, 2)} |"
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run JGAR Tier 1 synthetic variable-depth benchmarks.")
    p.add_argument("--task", choices=("parity", "carry_add", "pointer_chase"), default="carry_add")
    p.add_argument(
        "--modes",
        default="fixed,pondernet,residual_only,random_probe,jgar_dir",
        help="Comma-separated list of modes or 'all'.",
    )
    p.add_argument("--seeds", default="0,1,2", help="Comma-separated random seeds.")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--train-size", type=int, default=2000)
    p.add_argument("--eval-size", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--ood-max-steps", type=int, default=12)
    p.add_argument("--probe-cadence", type=int, default=1)
    p.add_argument("--hutchinson-probes", type=int, default=1)
    p.add_argument("--coupled-diagnostics", action="store_true", help="Disable stop-gradient sg(s) (Jacobian gaming ablation).")
    p.add_argument("--kl-beta", type=float, default=0.01)
    p.add_argument("--prior-lambda", type=float, default=0.25)
    p.add_argument(
        "--kl-warmup-epochs",
        type=float,
        default=0.0,
        help="Linearly ramp the KL/compute penalty from 0 to --kl-beta over this many epochs "
        "(per optimizer step), then hold. 0 (default) = no warmup, KL at full strength from step 0.",
    )
    p.add_argument(
        "--kl-warmup-delay-epochs",
        type=float,
        default=0.0,
        help="Hold the KL/compute penalty at exactly 0 for this many epochs before the ramp "
        "(pretrain-then-halt). 0 (default) = no delay.",
    )
    p.add_argument(
        "--task-loss",
        default="halt",
        choices=("halt", "uniform", "mix"),
        help="Task objective for halting modes (fixed always uses last-step CE): 'halt' = sum_t p_t CE_t "
        "(PonderNet, default); 'uniform' = mean_t CE_t (deep supervision); 'mix' = halt + w * uniform.",
    )
    p.add_argument("--uniform-weight", type=float, default=1.0, help="w for --task-loss mix.")
    p.add_argument(
        "--controller-type",
        default="concat",
        choices=("concat", "diag_only", "gated"),
        help="Halting controller architecture ('concat', 'diag_only', or v0.2 'gated').",
    )
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    p.add_argument("--output-json", default="", help="Optional path to save full JSON logs & trajectories.")
    return p.parse_args(argv)


def collect_run_metadata(
    argv: Sequence[str] | None,
    args: argparse.Namespace,
    modes: List[str],
    seeds: List[int],
    started_at: str,
    wall_seconds: float,
) -> Dict[str, object]:
    """Reproducibility sidecar: exact CLI, git commit, software/hardware, and wall time."""
    import platform
    import subprocess

    import torch

    def _git(*cmd: str) -> str:
        try:
            return subprocess.run(
                ["git", *cmd], cwd=_CODE_DIR, capture_output=True, text=True, check=True
            ).stdout.strip()
        except Exception:  # noqa: BLE001 - metadata is best-effort
            return ""

    cpu_brand = ""
    if sys.platform == "darwin":
        try:
            cpu_brand = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
            ).stdout.strip()
        except Exception:  # noqa: BLE001
            cpu_brand = ""
    resolved = resolve_device(args.device)
    cuda_device = torch.cuda.get_device_name(0) if resolved == "cuda" and torch.cuda.is_available() else ""
    cuda_version = torch.version.cuda if resolved == "cuda" and torch.cuda.is_available() else ""
    return {
        "argv": list(sys.argv[1:] if argv is None else argv),
        "args": vars(args),
        "modes": modes,
        "seeds": seeds,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "device_resolved": resolved,
        "cuda_device": cuda_device,
        "cuda_version": cuda_version,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "cpu_brand": cpu_brand,
        "torch_num_threads": torch.get_num_threads(),
        "started_at": started_at,
        "wall_seconds": round(wall_seconds, 1),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    modes = list(ALL_MODES) if args.modes.strip().lower() == "all" else [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    results: List[Dict[str, object]] = []
    t_wall_start = time.perf_counter()
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    for mode in modes:
        for seed in seeds:
            res = run_single_experiment(
                task=args.task,
                mode=mode,
                seed=seed,
                epochs=args.epochs,
                train_size=args.train_size,
                eval_size=args.eval_size,
                batch_size=args.batch_size,
                lr=args.lr,
                d_model=args.d_model,
                n_heads=args.n_heads,
                max_steps=args.max_steps,
                ood_max_steps=args.ood_max_steps,
                probe_cadence=args.probe_cadence,
                hutchinson_probes=args.hutchinson_probes,
                detach_diagnostics=not args.coupled_diagnostics,
                kl_beta=args.kl_beta,
                prior_lambda=args.prior_lambda,
                device_str=args.device,
                kl_warmup_epochs=args.kl_warmup_epochs,
                kl_warmup_delay_epochs=args.kl_warmup_delay_epochs,
                task_loss=args.task_loss,
                uniform_weight=args.uniform_weight,
                controller_type=args.controller_type,
            )
            results.append(res)
            print(
                f"[{args.task} | {mode:13s} | seed={seed}] "
                f"ID={res['id']['accuracy']*100:5.1f}% "  # type: ignore[index]
                f"OOD={res['ood']['accuracy']*100:5.1f}% "  # type: ignore[index]
                f"steps={res['id']['mean_steps']:4.2f} "  # type: ignore[index]
                f"rho={res['id']['depth_spearman']:+.3f} "  # type: ignore[index]
                f"({res['train_seconds']}s)"
            )

    print("\n### Markdown Summary (paste into Experiment Report Issue)\n")
    print(format_markdown_table(results))

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"\nSaved full JSON results & trajectories to {out_path}")
        meta_path = out_path.with_suffix(".meta.json")
        meta = collect_run_metadata(argv, args, modes, seeds, started_at, time.perf_counter() - t_wall_start)
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"Saved run metadata to {meta_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
