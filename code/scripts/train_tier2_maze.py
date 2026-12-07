#!/usr/bin/env python3
"""Tier 2 Grid Maze Shortest-Path training & ablation harness for JGAR.

Trains weight-tied Recurrent Transformers on H x W mazes stratified by exact
BFS shortest-path distance d*(x), with linear KL warmup to avoid the Epoch-0
under-training trap diagnosed in Issue #1.

Evaluates:
  - Exact-match maze solve rate (%) & cell-level accuracy (ID and OOD deeper mazes)
  - Expected halting depth E[T] & Spearman rho(E[T|x], d*(x))
  - Probe-inclusive training time & eval ms/example
  - Optional per-cell JVP sensitivity wavefront maps for visualization
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from jgar.maze import (  # noqa: E402
    JGARGridMazeConfig,
    JGARGridMazeModel,
    MazeExample,
    compute_maze_loss,
    generate_maze_dataset,
)
from scripts.train_tier1 import resolve_device, spearman_rank_corr  # noqa: E402

ALL_MODES = (
    "fixed",
    "pondernet",
    "residual_only",
    "random_probe",
    "jgar_dir",
    "jgar_fd",
    "jgar_hutch",
    "jgar_full",
)


def run_maze_experiment(
    mode: str,
    seed: int,
    controller_type: str = "concat",
    grid_size: int = 9,
    id_min_path: int = 2,
    id_max_path: int = 10,
    ood_min_path: int = 11,
    ood_max_path: int = 18,
    train_size: int = 4000,
    eval_size: int = 500,
    epochs: int = 25,
    kl_warmup_epochs: int = 10,
    batch_size: int = 64,
    lr: float = 2e-3,
    d_model: int = 128,
    n_heads: int = 4,
    max_steps: int = 10,
    ood_max_steps: int = 16,
    probe_cadence: int = 1,
    hutchinson_probes: int = 1,
    detach_diagnostics: bool = True,
    kl_beta: float = 0.03,
    prior_lambda: float = 0.2,
    device_str: str = "auto",
    save_sample_wavefront: bool = True,
) -> Dict[str, object]:
    import torch

    torch.manual_seed(seed)
    device = torch.device(resolve_device(device_str))

    train_data = generate_maze_dataset(train_size, grid_size=grid_size, min_path_len=id_min_path, max_path_len=id_max_path, seed=seed)
    id_data = generate_maze_dataset(eval_size, grid_size=grid_size, min_path_len=id_min_path, max_path_len=id_max_path, seed=seed + 1000)
    ood_data = generate_maze_dataset(eval_size, grid_size=grid_size, min_path_len=ood_min_path, max_path_len=ood_max_path, seed=seed + 2000)

    cfg = JGARGridMazeConfig(
        grid_size=grid_size,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=2 * d_model,
        max_steps=max_steps,
        mode=mode,  # type: ignore[arg-type]
        controller_type=controller_type,  # type: ignore[arg-type]
        probe_cadence=probe_cadence,
        hutchinson_probes=hutchinson_probes,
        detach_diagnostics=detach_diagnostics,
        kl_beta=kl_beta,
        prior_lambda=prior_lambda,
    )
    model = JGARGridMazeModel(cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    def to_tensors(split: List[MazeExample]):
        grids = torch.tensor([ex["grid"] for ex in split], dtype=torch.long)
        masks = torch.tensor([ex["path_mask"] for ex in split], dtype=torch.long)
        depths = [ex["depth"] for ex in split]
        return grids, masks, depths

    tr_x, tr_y, _ = to_tensors(train_data)
    id_x, id_y, id_depths = to_tensors(id_data)
    ood_x, ood_y, ood_depths = to_tensors(ood_data)

    t_start = time.perf_counter()
    model.train()
    n_train = tr_x.shape[0]
    for epoch in range(epochs):
        # Linear KL warmup: 0 during early epochs so backbone learns maze routing first
        if kl_warmup_epochs <= 0:
            cur_beta = kl_beta
        elif epoch < kl_warmup_epochs:
            cur_beta = 0.0
        else:
            ramp = min(1.0, float(epoch - kl_warmup_epochs + 1) / max(1.0, float(epochs - kl_warmup_epochs) * 0.5))
            cur_beta = kl_beta * ramp

        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx = tr_x[idx].to(device)
            by = tr_y[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(bx, max_steps=max_steps)
            losses = compute_maze_loss(out, by, cfg, kl_weight_override=cur_beta)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - t_start

    def evaluate(x_all, y_all, depths_all: List[int], eval_steps: int) -> Dict[str, object]:
        model.eval()
        exact_matches = 0
        cell_correct = 0
        cell_total = 0
        total = 0
        expected_steps_all: List[float] = []
        delta_means: List[List[float]] = []
        kappa_means: List[List[float]] = []
        rayleigh_means: List[List[float]] = []

        t0 = time.perf_counter()
        with torch.no_grad():
            for start in range(0, x_all.shape[0], batch_size):
                bx = x_all[start : start + batch_size].to(device)
                by = y_all[start : start + batch_size].to(device)
                with torch.enable_grad():
                    out = model(bx, max_steps=eval_steps)
                preds = out.final_logits.detach().argmax(dim=-1)  # (B, L)
                cell_eq = (preds == by)
                exact_matches += int(cell_eq.all(dim=-1).sum().item())
                cell_correct += int(cell_eq.sum().item())
                cell_total += int(by.numel())
                total += int(by.shape[0])
                expected_steps_all.extend(out.expected_steps.detach().cpu().tolist())
                delta_means.append([d.mean().item() for d in out.diagnostics["delta"]])
                kappa_means.append([k.mean().item() for k in out.diagnostics["kappa"]])
                rayleigh_means.append([rq.mean().item() for rq in out.diagnostics["rayleigh"]])
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        avg_delta = [sum(col) / len(col) for col in zip(*delta_means)] if delta_means else []
        avg_kappa = [sum(col) / len(col) for col in zip(*kappa_means)] if kappa_means else []
        avg_rayleigh = [sum(col) / len(col) for col in zip(*rayleigh_means)] if rayleigh_means else []

        return {
            "exact_match": exact_matches / max(1, total),
            "cell_accuracy": cell_correct / max(1, cell_total),
            "mean_steps": sum(expected_steps_all) / max(1, len(expected_steps_all)),
            "depth_spearman": spearman_rank_corr(expected_steps_all, [float(d) for d in depths_all]),
            "eval_ms_per_example": elapsed_ms / max(1, total),
            "trajectory_delta": avg_delta,
            "trajectory_kappa": avg_kappa,
            "trajectory_rayleigh": avg_rayleigh,
        }

    id_metrics = evaluate(id_x, id_y, id_depths, eval_steps=max_steps)
    ood_metrics = evaluate(ood_x, ood_y, ood_depths, eval_steps=ood_max_steps)

    sample_wavefront = None
    if save_sample_wavefront and seed == 0 and mode in ("jgar_dir", "jgar_fd", "jgar_full", "jgar_v2_dir", "jgar_v2_fd"):
        # Record per-cell sensitivity wavefront on one hard OOD maze for visualization
        model.eval()
        sample_idx = max(range(len(ood_depths)), key=lambda i: ood_depths[i])
        sx = ood_x[sample_idx : sample_idx + 1].to(device)
        with torch.enable_grad():
            sout = model(sx, max_steps=ood_max_steps, record_per_cell_sensitivity=True)
        sample_wavefront = {
            "grid_size": grid_size,
            "grid": ood_data[sample_idx]["grid"],
            "true_mask": ood_data[sample_idx]["path_mask"],
            "pred_mask": sout.final_logits.detach().argmax(dim=-1)[0].cpu().tolist(),
            "true_depth": ood_depths[sample_idx],
            "expected_steps": float(sout.expected_steps.detach()[0].item()),
            "per_step_cell_kappa": [ck[0].cpu().tolist() for ck in sout.per_cell_kappa],
        }

    return {
        "task": f"maze_{grid_size}x{grid_size}",
        "mode": mode,
        "seed": seed,
        "device": str(device),
        "params": param_count,
        "train_seconds": round(train_seconds, 2),
        "kl_warmup_epochs": kl_warmup_epochs,
        "config": asdict(cfg),
        "id": id_metrics,
        "ood": ood_metrics,
        "sample_wavefront": sample_wavefront,
    }


def _fmt(vals: List[float], scale: float = 1.0, dec: int = 2) -> str:
    s = [v * scale for v in vals]
    m = statistics.mean(s)
    if len(s) < 2:
        return f"{m:.{dec}f}"
    return f"{m:.{dec}f} ± {statistics.stdev(s):.{dec}f}"


def format_maze_markdown(results: List[Dict[str, object]]) -> str:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for r in results:
        grouped.setdefault(str(r["mode"]), []).append(r)
    lines = [
        "| Mode | Params | ID Exact (%) | OOD Exact (%) | ID Cell (%) | Mean Steps (ID) | Depth Spearman ρ | Train (s) | Eval ms/ex |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, rows in grouped.items():
        params = int(rows[0]["params"])  # type: ignore[arg-type]
        lines.append(
            f"| `{mode}` | {params:,} | "
            f"{_fmt([float(r['id']['exact_match']) for r in rows], 100, 1)} | "  # type: ignore[index]
            f"{_fmt([float(r['ood']['exact_match']) for r in rows], 100, 1)} | "  # type: ignore[index]
            f"{_fmt([float(r['id']['cell_accuracy']) for r in rows], 100, 1)} | "  # type: ignore[index]
            f"{_fmt([float(r['id']['mean_steps']) for r in rows], 1, 2)} | "  # type: ignore[index]
            f"{_fmt([float(r['id']['depth_spearman']) for r in rows], 1, 3)} | "  # type: ignore[index]
            f"{_fmt([float(r['train_seconds']) for r in rows], 1, 1)} | "
            f"{_fmt([float(r['id']['eval_ms_per_example']) for r in rows], 1, 2)} |"  # type: ignore[index]
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Tier 2 Grid Maze JGAR benchmarks.")
    p.add_argument("--modes", default="fixed,pondernet,residual_only,random_probe,jgar_dir,jgar_fd")
    p.add_argument("--controller-type", default="concat", choices=("concat", "diag_only", "gated"))
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--grid-size", type=int, default=9)
    p.add_argument("--id-min-path", type=int, default=2)
    p.add_argument("--id-max-path", type=int, default=10)
    p.add_argument("--ood-min-path", type=int, default=11)
    p.add_argument("--ood-max-path", type=int, default=18)
    p.add_argument("--train-size", type=int, default=4000)
    p.add_argument("--eval-size", type=int, default=500)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--kl-warmup-epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=10)
    p.add_argument("--ood-max-steps", type=int, default=16)
    p.add_argument("--probe-cadence", type=int, default=1)
    p.add_argument("--kl-beta", type=float, default=0.03)
    p.add_argument("--prior-lambda", type=float, default=0.2)
    p.add_argument("--coupled-diagnostics", action="store_true")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    p.add_argument("--output-json", default="")
    return p.parse_args(argv)


def _parse_seeds(spec: str) -> List[int]:
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    modes = list(ALL_MODES) if args.modes.strip().lower() == "all" else [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = _parse_seeds(args.seeds)

    out_path = Path(args.output_json) if args.output_json else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, object]] = []
    for mode in modes:
        for seed in seeds:
            res = run_maze_experiment(
                mode=mode,
                seed=seed,
                controller_type=args.controller_type,
                grid_size=args.grid_size,
                id_min_path=args.id_min_path,
                id_max_path=args.id_max_path,
                ood_min_path=args.ood_min_path,
                ood_max_path=args.ood_max_path,
                train_size=args.train_size,
                eval_size=args.eval_size,
                epochs=args.epochs,
                kl_warmup_epochs=args.kl_warmup_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                d_model=args.d_model,
                n_heads=args.n_heads,
                max_steps=args.max_steps,
                ood_max_steps=args.ood_max_steps,
                probe_cadence=args.probe_cadence,
                detach_diagnostics=not args.coupled_diagnostics,
                kl_beta=args.kl_beta,
                prior_lambda=args.prior_lambda,
                device_str=args.device,
            )
            results.append(res)
            print(
                f"[maze_{args.grid_size}x{args.grid_size} | {mode:13s} | seed={seed:2d}] "
                f"ID_exact={res['id']['exact_match']*100:5.1f}% "  # type: ignore[index]
                f"OOD_exact={res['ood']['exact_match']*100:5.1f}% "  # type: ignore[index]
                f"steps={res['id']['mean_steps']:4.2f} "  # type: ignore[index]
                f"rho={res['id']['depth_spearman']:+.3f} "  # type: ignore[index]
                f"({res['train_seconds']}s)",
                flush=True,
            )
            if out_path is not None:
                out_path.write_text(json.dumps(results, indent=2))

    print("\n### Tier 2 Maze Markdown Summary\n", flush=True)
    print(format_maze_markdown(results), flush=True)

    if out_path is not None:
        print(f"\nSaved full JSON results to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
