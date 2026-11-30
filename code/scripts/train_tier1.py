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
) -> Dict[str, object]:
    """Train and evaluate one (task, mode, seed) configuration."""
    import torch
    from jgar.model import JGARConfig, JGARTransformer, compute_jgar_loss

    torch.manual_seed(seed)
    device = torch.device(resolve_device(device_str))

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
        probe_cadence=probe_cadence,
        hutchinson_probes=hutchinson_probes,
        detach_diagnostics=detach_diagnostics,
        kl_beta=kl_beta,
        prior_lambda=prior_lambda,
        pool="last" if task == "pointer_chase" else "mean",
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
    t_train_start = time.perf_counter()
    model.train()
    n_train = tr_x.shape[0]
    for _epoch in range(epochs):
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx = tr_x[idx].to(device)
            by = tr_y[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(bx, max_steps=max_steps, early_stop=False)
            losses = compute_jgar_loss(out, by, cfg)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    train_seconds = time.perf_counter() - t_train_start

    def evaluate(x_all, y_all, depths_all: List[int], eval_steps: int) -> Dict[str, object]:
        model.eval()
        correct = 0
        total = 0
        expected_steps_all: List[float] = []
        correct_flags: List[int] = []
        delta_means: List[List[float]] = []
        kappa_means: List[List[float]] = []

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
                expected_steps_all.extend(out.expected_steps.detach().cpu().tolist())
                delta_means.append([d.mean().item() for d in out.diagnostics["delta"]])
                kappa_means.append([k.mean().item() for k in out.diagnostics["kappa"]])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Per-depth stratification (accuracy & mean expected steps for each exact d*(x))
        by_depth: Dict[str, Dict[str, float]] = {}
        for d_val in sorted(set(depths_all)):
            idxs = [i for i, dv in enumerate(depths_all) if dv == d_val]
            by_depth[str(d_val)] = {
                "count": float(len(idxs)),
                "accuracy": sum(correct_flags[i] for i in idxs) / max(1, len(idxs)),
                "mean_steps": sum(expected_steps_all[i] for i in idxs) / max(1, len(idxs)),
            }

        # Average per-step trajectory across batches
        avg_delta = [sum(col) / len(col) for col in zip(*delta_means)] if delta_means else []
        avg_kappa = [sum(col) / len(col) for col in zip(*kappa_means)] if kappa_means else []

        return {
            "accuracy": correct / max(1, total),
            "mean_steps": sum(expected_steps_all) / max(1, len(expected_steps_all)),
            "depth_spearman": spearman_rank_corr(expected_steps_all, [float(d) for d in depths_all]),
            "eval_ms_per_example": elapsed_ms / max(1, total),
            "by_depth": by_depth,
            "trajectory_delta": avg_delta,
            "trajectory_kappa": avg_kappa,
        }

    id_metrics = evaluate(id_x, id_y, id_depths, eval_steps=max_steps)
    ood_metrics = evaluate(ood_x, ood_y, ood_depths, eval_steps=ood_max_steps)

    return {
        "task": task,
        "mode": mode,
        "seed": seed,
        "device": str(device),
        "params": param_count,
        "train_seconds": round(train_seconds, 3),
        "config": asdict(cfg),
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
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    p.add_argument("--output-json", default="", help="Optional path to save full JSON logs & trajectories.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    modes = list(ALL_MODES) if args.modes.strip().lower() == "all" else [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    results: List[Dict[str, object]] = []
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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
