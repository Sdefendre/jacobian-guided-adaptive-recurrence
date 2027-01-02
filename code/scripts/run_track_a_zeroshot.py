#!/usr/bin/env python3
"""Track A Runner: Zero-Shot Test-Time Stopping (No Learned Halting Gate).

Trains frozen gate-free anytime recurrent backbones (uniform all-step CE, zero
halting parameters, zero KL penalty) on:
  - Tier 2: 7x7 Grid Maze shortest-path solver (T_max = 8, 160K params)
  - Tier 3: WikiText-2 byte-level Causal LM (T_max = 6, 2.17M params)

Evaluates all zero-shot stopping rules on the EXACT SAME frozen checkpoint per
seed (zero training-run variance between rules), recording:
  - Full compute-quality Pareto curves (Steps AND FLOP-adjusted core passes)
  - Exact interpolated quality at pre-registered target step budgets
  - Normalized AUC across the compute-quality frontier
  - Difficulty alignment Spearman rho(T_stop, d*(x)) / rho(T_stop, surprisal)
  - True causal state-freezing verification on Tier 3 LM at target budget T* = 3.0
  - Incremental per-seed JSON checkpointing
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Sequence

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from jgar.zeroshot import (  # noqa: E402
    collect_lm_step_traces,
    collect_maze_step_traces,
    evaluate_fixed_step_curve,
    evaluate_lm_causal_state_freeze,
    evaluate_rule_pareto_curve,
    require_sparse_cadence_curves,
    train_anytime_lm_backbone,
    train_anytime_maze_backbone,
)
from scripts.train_tier1 import resolve_device  # noqa: E402
from scripts.train_tier3_lm import load_lm_tokens  # noqa: E402


MAZE_RULES: Sequence[tuple[str, int]] = (
    ("random_exit", 0),
    ("delta", 0),
    ("max_cell_delta", 0),
    ("entropy", 0),
    ("max_cell_entropy", 0),
    ("logit_kl", 0),
    ("kappa_g", 1),
    ("kappa_g_smooth_rho", 1),
    ("kappa_g_contractive", 1),
    ("max_cell_kappa_g", 1),
    ("kappa_g_rel", 1),
    ("oracle", 0),
)

LM_RULES: Sequence[tuple[str, int]] = (
    ("random_exit", 0),
    ("delta", 0),
    ("entropy", 0),
    ("logit_kl", 0),
    ("kappa_g", 1),
    ("kappa_g_rel", 1),
    ("abs_rayleigh_g", 1),
    ("oracle", 0),
)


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


def load_resumable(path: Path, settings: Dict[str, object]) -> List[Dict[str, object]]:
    """Load finished seeds, refusing rows recorded under other settings or before the cadence fix.

    Rows written before settings were recorded can only be checked on the fields they hold.
    """
    rows = json.loads(path.read_text())
    for r in rows:
        saved = r.get("settings", r)
        changed = {k: (saved[k], v) for k, v in settings.items() if k in saved and saved[k] != v}
        if changed:
            detail = ", ".join(f"{k}: saved {a}, requested {b}" for k, (a, b) in changed.items())
            raise ValueError(f"Cannot resume {path}: seed {r['seed']} used other settings ({detail})")
    require_sparse_cadence_curves(f"Cannot resume {path}", rows)
    return rows


def run_maze_seed(
    seed: int,
    device_str: str = "auto",
    grid_size: int = 7,
    id_min_path: int = 2,
    id_max_path: int = 8,
    ood_min_path: int = 9,
    ood_max_path: int = 14,
    train_size: int = 4000,
    eval_size: int = 500,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 2e-3,
    d_model: int = 128,
    n_heads: int = 4,
    max_steps: int = 8,
    ood_max_steps: int = 12,
    fd_step_size: float = 5e-4,
) -> Dict[str, object]:
    import torch

    device = torch.device(resolve_device(device_str))
    model, meta = train_anytime_maze_backbone(
        seed=seed,
        grid_size=grid_size,
        id_min_path=id_min_path,
        id_max_path=id_max_path,
        ood_min_path=ood_min_path,
        ood_max_path=ood_max_path,
        train_size=train_size,
        eval_size=eval_size,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        d_model=d_model,
        n_heads=n_heads,
        max_steps=max_steps,
        device=device,
    )

    id_traces = collect_maze_step_traces(
        model,
        meta["id_x"],  # type: ignore[arg-type]
        meta["id_y"],  # type: ignore[arg-type]
        eval_steps=max_steps,
        batch_size=batch_size,
        fd_step_size=fd_step_size,
        seed=seed,
    )
    ood_traces = collect_maze_step_traces(
        model,
        meta["ood_x"],  # type: ignore[arg-type]
        meta["ood_y"],  # type: ignore[arg-type]
        eval_steps=ood_max_steps,
        batch_size=batch_size,
        fd_step_size=fd_step_size,
        seed=seed + 500,
    )

    id_budgets = (2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
    id_auc_range = (2.0, float(max_steps - 1))
    id_rules: Dict[str, object] = {
        "fixed_step": evaluate_fixed_step_curve(
            id_traces["exact"],
            target_budgets=id_budgets,
            auc_range=id_auc_range,
            secondary_step_values=id_traces["cell_acc"],
        )
    }
    for rule_name, cadence in MAZE_RULES:
        id_rules[rule_name] = evaluate_rule_pareto_curve(
            id_traces[rule_name],
            id_traces["exact"],
            difficulty=meta["id_depths"],  # type: ignore[arg-type]
            probe_cadence=cadence,
            target_budgets=id_budgets,
            auc_range=id_auc_range,
            secondary_step_values=id_traces["cell_acc"],
        )

    ood_budgets = (4.0, 6.0, 8.0)
    ood_auc_range = (3.0, float(ood_max_steps - 1))
    ood_rules: Dict[str, object] = {
        "fixed_step": evaluate_fixed_step_curve(
            ood_traces["exact"],
            target_budgets=ood_budgets,
            auc_range=ood_auc_range,
            secondary_step_values=ood_traces["cell_acc"],
        )
    }
    for rule_name, cadence in MAZE_RULES:
        ood_rules[rule_name] = evaluate_rule_pareto_curve(
            ood_traces[rule_name],
            ood_traces["exact"],
            difficulty=meta["ood_depths"],  # type: ignore[arg-type]
            probe_cadence=cadence,
            target_budgets=ood_budgets,
            auc_range=ood_auc_range,
            secondary_step_values=ood_traces["cell_acc"],
        )

    return {
        "benchmark": f"maze_{grid_size}x{grid_size}",
        "seed": seed,
        "device": str(device),
        "params": meta["params"],
        "train_seconds": meta["train_seconds"],
        "max_steps": max_steps,
        "ood_max_steps": ood_max_steps,
        "id_step_exact": [round(float(x), 4) for x in id_traces["exact"].mean(dim=0).tolist()],
        "id_step_delta": [round(float(x), 4) for x in id_traces["delta"].mean(dim=0).tolist()],
        "id_step_kappa_g": [round(float(x), 4) for x in id_traces["kappa_g"].mean(dim=0).tolist()],
        "id_step_rayleigh_g": [round(float(x), 4) for x in id_traces["rayleigh_g"].mean(dim=0).tolist()],
        "ood_step_exact": [round(float(x), 4) for x in ood_traces["exact"].mean(dim=0).tolist()],
        "id_rules": id_rules,
        "ood_rules": ood_rules,
    }


def run_lm_seed(
    seed: int,
    train_stream,
    val_stream,
    vocab_size: int,
    dataset_name: str = "wikitext2",
    device_str: str = "auto",
    d_model: int = 256,
    n_heads: int = 8,
    d_ff: int = 1024,
    seq_len: int = 128,
    n_prelude_layers: int = 1,
    n_recurrent_layers: int = 2,
    max_steps: int = 6,
    train_steps: int = 400,
    eval_batches: int = 24,
    batch_size: int = 16,
    lr: float = 6e-4,
    fd_step_size: float = 5e-4,
    verify_state_freeze: bool = True,
) -> Dict[str, object]:
    import torch

    device = torch.device(resolve_device(device_str))
    model, meta = train_anytime_lm_backbone(
        seed=seed,
        train_stream=train_stream,
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        seq_len=seq_len,
        n_prelude_layers=n_prelude_layers,
        n_recurrent_layers=n_recurrent_layers,
        max_steps=max_steps,
        train_steps=train_steps,
        batch_size=batch_size,
        lr=lr,
        device=device,
    )

    traces = collect_lm_step_traces(
        model,
        val_stream,
        eval_batches=eval_batches,
        batch_size=batch_size,
        seq_len=seq_len,
        fd_step_size=fd_step_size,
        seed=seed,
    )

    budgets = (2.0, 3.0, 4.0, 5.0)
    auc_range = (2.0, float(max_steps - 1))
    rules: Dict[str, object] = {
        "fixed_step": evaluate_fixed_step_curve(
            traces["nll"],
            target_budgets=budgets,
            auc_range=auc_range,
        )
    }
    for rule_name, cadence in LM_RULES:
        rules[rule_name] = evaluate_rule_pareto_curve(
            traces[rule_name],
            traces["nll"],
            difficulty=traces["final_surprisal"],
            probe_cadence=cadence,
            target_budgets=budgets,
            auc_range=auc_range,
        )

    # True causal state-freezing realism check at target budget T* = 3.0
    state_freeze: Dict[str, object] = {}
    if verify_state_freeze:
        for rname in ("delta", "entropy", "kappa_g", "kappa_g_rel", "abs_rayleigh_g"):
            info = rules[rname]["at_budget"]["3.0"]  # type: ignore[index]
            tau = info["closest_threshold"]
            if tau is not None and math.isfinite(tau):
                state_freeze[rname] = evaluate_lm_causal_state_freeze(
                    model,
                    val_stream,
                    rule=rname,
                    threshold=float(tau),
                    eval_batches=eval_batches,
                    batch_size=batch_size,
                    seq_len=seq_len,
                    fd_step_size=fd_step_size,
                )

    step_nll = [float(x) for x in traces["nll"].mean(dim=0).tolist()]
    return {
        "benchmark": f"lm_{dataset_name}",
        "seed": seed,
        "device": str(device),
        "params": meta["params"],
        "train_seconds": meta["train_seconds"],
        "train_tok_per_sec": meta["train_tok_per_sec"],
        "max_steps": max_steps,
        "val_step_nll": [round(x, 4) for x in step_nll],
        "val_step_ppl": [round(math.exp(min(20.0, x)), 3) for x in step_nll],
        "val_step_delta": [round(float(x), 4) for x in traces["delta"].mean(dim=0).tolist()],
        "val_step_kappa_g": [round(float(x), 4) for x in traces["kappa_g"].mean(dim=0).tolist()],
        "val_step_rayleigh_g": [round(float(x), 4) for x in traces["rayleigh_g"].mean(dim=0).tolist()],
        "rules": rules,
        "causal_state_freeze_at_3": state_freeze,
    }


def _print_maze_summary(rows: List[Dict[str, object]]) -> None:
    print("\n### Tier 2 Maze Zero-Shot Summary (ID Exact Match @ T=4.0 & AUC [2,7])\n", flush=True)
    print("| Rule | Exact @ T=4.0 (%) | AUC [2,7] (%) | Depth ρ @ T=4.0 | Core Passes @ T=4.0 | Exact @ 4.0 Passes (%) |", flush=True)
    print("|---|---:|---:|---:|---:|---:|", flush=True)
    rule_names = ["fixed_step"] + [r for r, _ in MAZE_RULES]
    for rn in rule_names:
        m4 = [r["id_rules"][rn]["at_budget"]["4.0"]["metric_at_steps"] * 100 for r in rows if r["id_rules"][rn]["at_budget"]["4.0"]["metric_at_steps"] is not None]  # type: ignore[index]
        auc = [r["id_rules"][rn]["auc_steps"] * 100 for r in rows if r["id_rules"][rn]["auc_steps"] is not None]  # type: ignore[index]
        rho = [r["id_rules"][rn]["at_budget"]["4.0"]["difficulty_spearman"] for r in rows if r["id_rules"][rn]["at_budget"]["4.0"]["difficulty_spearman"] is not None]  # type: ignore[index]
        cp = [r["id_rules"][rn]["at_budget"]["4.0"]["core_passes_at_steps"] for r in rows if r["id_rules"][rn]["at_budget"]["4.0"]["core_passes_at_steps"] is not None]  # type: ignore[index]
        mf = [r["id_rules"][rn]["at_budget"]["4.0"]["metric_at_core_passes"] * 100 for r in rows if r["id_rules"][rn]["at_budget"]["4.0"]["metric_at_core_passes"] is not None]  # type: ignore[index]

        def fmt(vals: List[float], dec: int = 2) -> str:
            if not vals:
                return "n/a"
            return f"{statistics.mean(vals):.{dec}f}" if len(vals) < 2 else f"{statistics.mean(vals):.{dec}f} ± {statistics.stdev(vals):.{dec}f}"

        print(f"| `{rn}` | {fmt(m4, 2)} | {fmt(auc, 2)} | {fmt(rho, 3)} | {fmt(cp, 2)} | {fmt(mf, 2)} |", flush=True)


def _print_lm_summary(rows: List[Dict[str, object]]) -> None:
    print("\n### Tier 3 Causal LM Zero-Shot Summary (Val PPL ↓ @ T=3.0 & AUC NLL [2,5])\n", flush=True)
    print("| Rule | PPL @ T=3.0 ↓ | AUC PPL [2,5] ↓ | Surp ρ @ T=3.0 | Core Passes @ T=3.0 | State-Freeze PPL ↓ (T) |", flush=True)
    print("|---|---:|---:|---:|---:|---:|", flush=True)
    rule_names = ["fixed_step"] + [r for r, _ in LM_RULES]
    for rn in rule_names:
        p3 = [math.exp(r["rules"][rn]["at_budget"]["3.0"]["metric_at_steps"]) for r in rows if r["rules"][rn]["at_budget"]["3.0"]["metric_at_steps"] is not None]  # type: ignore[index]
        ap = [math.exp(r["rules"][rn]["auc_steps"]) for r in rows if r["rules"][rn]["auc_steps"] is not None]  # type: ignore[index]
        rho = [r["rules"][rn]["at_budget"]["3.0"]["difficulty_spearman"] for r in rows if r["rules"][rn]["at_budget"]["3.0"]["difficulty_spearman"] is not None]  # type: ignore[index]
        cp = [r["rules"][rn]["at_budget"]["3.0"]["core_passes_at_steps"] for r in rows if r["rules"][rn]["at_budget"]["3.0"]["core_passes_at_steps"] is not None]  # type: ignore[index]
        sf_p = [r["causal_state_freeze_at_3"][rn]["perplexity"] for r in rows if rn in r.get("causal_state_freeze_at_3", {})]  # type: ignore[index]
        sf_t = [r["causal_state_freeze_at_3"][rn]["mean_steps"] for r in rows if rn in r.get("causal_state_freeze_at_3", {})]  # type: ignore[index]

        def fmt(vals: List[float], dec: int = 2) -> str:
            if not vals:
                return "n/a"
            return f"{statistics.mean(vals):.{dec}f}" if len(vals) < 2 else f"{statistics.mean(vals):.{dec}f} ± {statistics.stdev(vals):.{dec}f}"

        sf_str = f"{fmt(sf_p, 2)} ({fmt(sf_t, 2)})" if sf_p else "—"
        print(f"| `{rn}` | {fmt(p3, 3)} | {fmt(ap, 3)} | {fmt(rho, 3)} | {fmt(cp, 2)} | {sf_str} |", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Track A Zero-Shot Test-Time Stopping experiments.")
    p.add_argument("--benchmark", choices=("maze", "lm", "both"), default="both")
    p.add_argument("--seeds", default="0")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    # Maze hyperparams (matched to Tier 2 Round 2)
    p.add_argument("--grid-size", type=int, default=7)
    p.add_argument("--train-size", type=int, default=4000)
    p.add_argument("--eval-size", type=int, default=500)
    p.add_argument("--maze-epochs", type=int, default=25)
    p.add_argument("--maze-max-steps", type=int, default=8)
    p.add_argument("--maze-ood-max-steps", type=int, default=12)
    # LM hyperparams (matched to Tier 3 Round 2)
    p.add_argument("--dataset", choices=("wikitext2", "tinystories", "synthetic"), default="wikitext2")
    p.add_argument("--tokenizer", choices=("byte", "gpt2"), default="byte")
    p.add_argument("--lm-prelude-layers", type=int, default=0)
    p.add_argument("--lm-recurrent-layers", type=int, default=1)
    p.add_argument("--lm-train-steps", type=int, default=800)
    p.add_argument("--lm-lr", type=float, default=8e-4)
    p.add_argument("--lm-max-steps", type=int, default=6)
    p.add_argument("--lm-eval-batches", type=int, default=24)
    p.add_argument("--no-state-freeze", action="store_true")
    p.add_argument("--maze-output-json", default="")
    p.add_argument("--lm-output-json", default="")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = _parse_seeds(args.seeds)

    if args.benchmark in ("maze", "both"):
        settings: Dict[str, object] = dict(
            grid_size=args.grid_size,
            train_size=args.train_size,
            eval_size=args.eval_size,
            epochs=args.maze_epochs,
            max_steps=args.maze_max_steps,
            ood_max_steps=args.maze_ood_max_steps,
        )
        out_path = Path(args.maze_output_json) if args.maze_output_json else None
        rows: List[Dict[str, object]] = []
        done_seeds = set()
        if out_path is not None and out_path.exists():
            rows = load_resumable(out_path, settings)
            done_seeds = {int(r["seed"]) for r in rows}
            print(f"[maze] Resuming with {len(done_seeds)} completed seed(s): {sorted(done_seeds)}", flush=True)
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)

        for s in seeds:
            if s in done_seeds:
                continue
            res = run_maze_seed(seed=s, device_str=args.device, **settings)  # type: ignore[arg-type]
            res["settings"] = settings
            rows.append(res)
            rows.sort(key=lambda r: int(r["seed"]))
            if out_path is not None:
                out_path.write_text(json.dumps(rows, indent=2))
            ir = res["id_rules"]  # type: ignore[index]
            def _pct(rn: str) -> str:
                v = ir[rn]["at_budget"]["3.0"]["metric_at_steps"]
                return "n/a" if v is None else f"{v * 100:.1f}%"

            print(
                f"[maze | seed={s:2d}] steps1..8={[round(v*100,1) for v in res['id_step_exact']]} | "  # type: ignore[index]
                f"@T=3: fixed={_pct('fixed_step')} "
                f"delta={_pct('delta')} "
                f"ent={_pct('entropy')} "
                f"kG={_pct('kappa_g')} "
                f"oracle={_pct('oracle')} "
                f"({res['train_seconds']}s)",
                flush=True,
            )
        _print_maze_summary(rows)

    if args.benchmark in ("lm", "both"):
        settings = dict(
            dataset_name=args.dataset,
            n_prelude_layers=args.lm_prelude_layers,
            n_recurrent_layers=args.lm_recurrent_layers,
            max_steps=args.lm_max_steps,
            train_steps=args.lm_train_steps,
            eval_batches=args.lm_eval_batches,
            lr=args.lm_lr,
            verify_state_freeze=not args.no_state_freeze,
        )
        lm_settings = dict(settings, tokenizer=args.tokenizer)
        print(f"\nLoading LM dataset '{args.dataset}' (tokenizer={args.tokenizer})...", flush=True)
        train_stream, val_stream, vocab_size, _ = load_lm_tokens(args.dataset, tokenizer_type=args.tokenizer)
        out_path = Path(args.lm_output_json) if args.lm_output_json else None
        rows = []
        done_seeds = set()
        if out_path is not None and out_path.exists():
            rows = load_resumable(out_path, lm_settings)
            done_seeds = {int(r["seed"]) for r in rows}
            print(f"[lm] Resuming with {len(done_seeds)} completed seed(s): {sorted(done_seeds)}", flush=True)
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)

        for s in seeds:
            if s in done_seeds:
                continue
            res = run_lm_seed(
                seed=s,
                train_stream=train_stream,
                val_stream=val_stream,
                vocab_size=vocab_size,
                device_str=args.device,
                **settings,  # type: ignore[arg-type]
            )
            res["settings"] = lm_settings
            rows.append(res)
            rows.sort(key=lambda r: int(r["seed"]))
            if out_path is not None:
                out_path.write_text(json.dumps(rows, indent=2))
            rl = res["rules"]  # type: ignore[index]
            print(
                f"[lm | seed={s:2d}] ppl1..6={res['val_step_ppl']} | "  # type: ignore[index]
                f"@T=3: fixed={math.exp(rl['fixed_step']['at_budget']['3.0']['metric_at_steps']):.2f} "
                f"delta={math.exp(rl['delta']['at_budget']['3.0']['metric_at_steps']):.2f} "
                f"ent={math.exp(rl['entropy']['at_budget']['3.0']['metric_at_steps']):.2f} "
                f"kG={math.exp(rl['kappa_g']['at_budget']['3.0']['metric_at_steps']):.2f} "
                f"kGrel={math.exp(rl['kappa_g_rel']['at_budget']['3.0']['metric_at_steps']):.2f} "
                f"({res['train_seconds']}s)",
                flush=True,
            )
        _print_lm_summary(rows)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
