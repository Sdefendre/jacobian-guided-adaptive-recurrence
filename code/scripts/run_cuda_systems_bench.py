#!/usr/bin/env python3
"""NVIDIA CUDA (and CPU fallback) systems & Track E scaling benchmark for JGAR.

Runs two complementary, counterbalanced fixed-depth systems studies:
  - Study 2A: Hidden-dimension (D in {64, 128, 256, 512}) x recurrence-depth
    (T in {4, 8, 16}) scaling of direct-G FD, naive-F FD, exact torch.func.jvp,
    and controls, plus full materialized Jacobian (torch.func.jacrev) O(D^2)
    memory/latency verification and empirical Eq. (12) break-even frontier.
  - Study 2B: Direct Track E replication of PR #24 on CUDA for the frozen
    Track A causal LM (d=256, H=8, d_ff=1024, T=6, L in {256, 512, 1024}).

All timings synchronize CUDA streams with CUDA events (or perf_counter_ns on
CPU) and record peak allocated CUDA memory via torch.cuda.max_memory_allocated.
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

DT_CONFIGS: Tuple[Tuple[str, int], ...] = (
    ("no_probe", 0),
    ("residual_only", 1),
    ("random_probe", 1),
    ("direct_g_fd", 1),
    ("direct_g_fd", 2),
    ("direct_g_fd", 4),
    ("naive_f_fd", 1),
    ("exact_jvp", 1),
    ("exact_jvp", 2),
    ("exact_jvp", 4),
)

TRACK_E_CONFIGS: Tuple[Tuple[str, int], ...] = (
    ("no_probe", 0),
    ("exact_jvp", 1),
    ("exact_jvp", 2),
    ("direct_fd", 1),
    ("direct_fd", 2),
    ("residual_only", 1),
    ("residual_only", 2),
    ("random_probe", 1),
    ("random_probe", 2),
)

FD_STEP_SIZE = 5e-4
TRACK_E_STEPS = 6


def scheduled(step_idx: int, cadence: int, total_steps: int) -> bool:
    """Return True if a diagnostic probe runs at step `step_idx` (omitting final step)."""
    return cadence > 0 and step_idx < total_steps - 1 and (step_idx % cadence) == 0


def probe_count(cadence: int, total_steps: int) -> int:
    return sum(1 for t in range(total_steps) if scheduled(t, cadence, total_steps))


def cyclic_order(
    configs: Sequence[Tuple[str, int]],
    tag: str,
    round_index: int,
) -> List[Tuple[str, int]]:
    """Deterministic cyclic Latin-square ordering per block of len(configs) rounds."""
    n_cfg = len(configs)
    block, shift = divmod(round_index, n_cfg)
    rng = random.Random(f"{tag}:block{block}")
    base = list(configs)
    rng.shuffle(base)
    return base[shift:] + base[:shift]


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return float(s[idx])


def empirical_breakeven(
    base_ms: float,
    probe_ms: float,
    total_steps: int,
    n_probes: int,
    cadence: int,
) -> Dict[str, float]:
    """Compute empirical probe cost c_probe, step overhead alpha, and Eq. (12) break-even."""
    if base_ms <= 0.0 or total_steps <= 0 or n_probes <= 0 or cadence <= 0:
        return {
            "latency_ratio": probe_ms / base_ms if base_ms > 0.0 else float("nan"),
            "c_probe_emp": 0.0,
            "alpha_emp": 0.0,
            "breakeven_ratio_emp": 1.0,
        }
    per_step_base = base_ms / float(total_steps)
    per_probe_added = (probe_ms - base_ms) / float(n_probes)
    c_probe = per_probe_added / per_step_base
    alpha = max(0.0, c_probe) / float(cadence)
    be_ratio = 1.0 / (1.0 + alpha)
    return {
        "latency_ratio": probe_ms / base_ms,
        "c_probe_emp": c_probe,
        "alpha_emp": alpha,
        "breakeven_ratio_emp": be_ratio,
    }


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_CODE_DIR, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def _resolve_device(requested: str):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _sync(torch_mod, device) -> None:
    if device.type == "cuda":
        torch_mod.cuda.synchronize(device)
    elif device.type == "mps":
        torch_mod.mps.synchronize()


def _timed_call(torch_mod, device, fn):
    """Run `fn()` and return `(result, elapsed_ms)` using CUDA events when on CUDA."""
    if device.type == "cuda":
        start = torch_mod.cuda.Event(enable_timing=True)
        end = torch_mod.cuda.Event(enable_timing=True)
        torch_mod.cuda.synchronize(device)
        start.record()
        out = fn()
        end.record()
        torch_mod.cuda.synchronize(device)
        return out, float(start.elapsed_time(end))
    _sync(torch_mod, device)
    t0 = time.perf_counter_ns()
    out = fn()
    _sync(torch_mod, device)
    return out, (time.perf_counter_ns() - t0) / 1e6


def _measure_peak_vram_mib(torch_mod, device, fn) -> Tuple[float | None, float | None]:
    """Return (peak_allocated_mib, delta_allocated_mib) for `fn()` on CUDA, else (None, None)."""
    if device.type != "cuda":
        fn()
        return None, None
    torch_mod.cuda.synchronize(device)
    base_bytes = torch_mod.cuda.memory_allocated(device)
    torch_mod.cuda.reset_peak_memory_stats(device)
    fn()
    torch_mod.cuda.synchronize(device)
    peak_bytes = torch_mod.cuda.max_memory_allocated(device)
    return peak_bytes / (1024.0 * 1024.0), max(0, peak_bytes - base_bytes) / (1024.0 * 1024.0)


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _dt_diagnostic(torch_mod, mode: str, block, anchor, h, g, jvp_fn, direct_fd_fn, naive_fd_fn):
    if mode == "exact_jvp":
        return jvp_fn(lambda s: block(s, anchor), h, g, detach_inputs=True, per_token=False)
    if mode == "direct_g_fd":
        return direct_fd_fn(
            lambda s: block.residual_update(s, anchor), h, g, step_size=FD_STEP_SIZE, per_token=False
        )
    if mode == "naive_f_fd":
        return naive_fd_fn(
            lambda s: block(s, anchor), h, h + g, g, step_size=2.0 * FD_STEP_SIZE, per_token=False
        )
    if mode == "residual_only":
        return (g.flatten(1).norm(dim=1) / (h.flatten(1).norm(dim=1) + 1e-6),)
    if mode == "random_probe":
        bsz = h.shape[0]
        kw = {"device": h.device, "dtype": h.dtype}
        return (
            torch_mod.exp(torch_mod.randn(bsz, **kw) * 0.25),
            torch_mod.randn(bsz, **kw) * 0.25,
        )
    raise ValueError(f"Unknown mode: {mode}")


def _dt_loop(torch_mod, mode: str, cadence: int, total_steps: int, block, anchor, h0, jvp_fn, direct_fd_fn, naive_fd_fn):
    h = h0
    diags = []
    for t in range(total_steps):
        g = block.residual_update(h, anchor)
        if scheduled(t, cadence, total_steps):
            diags.append((t, _dt_diagnostic(torch_mod, mode, block, anchor, h, g, jvp_fn, direct_fd_fn, naive_fd_fn)))
        h = h + g
    return h, diags


def run_dt_scaling(
    device,
    dims: Sequence[int],
    depths: Sequence[int],
    batch_size: int,
    seq_len: int,
    warmup: int,
    repeats: int,
    seed: int,
) -> Dict[str, Any]:
    """Study 2A: Hidden-dimension D x recurrence-depth T latency, throughput, VRAM, and break-even."""
    import torch
    from jgar.model import RecurrentTransformerBlock
    from jgar.probes import residual_jacobian_direct_fd, residual_jacobian_fd, residual_jacobian_jvp

    raw_timings: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    error_rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for d_model in dims:
            n_heads = 4 if d_model <= 128 else 8
            d_ff = 4 * d_model
            torch.manual_seed(seed + d_model)
            block = RecurrentTransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=0.0)
            block = block.to(device).eval().requires_grad_(False)
            param_count = sum(p.numel() for p in block.parameters())
            anchor = torch.randn(batch_size, seq_len, d_model, device=device)
            h0 = anchor.clone()

            for total_steps in depths:
                # Untimed numerical verification against exact JVP on identical native states
                h_cur = h0.clone()
                dir_k_errs: List[float] = []
                dir_r_errs: List[float] = []
                naive_k_errs: List[float] = []
                naive_r_errs: List[float] = []
                for t in range(total_steps):
                    g_cur = block.residual_update(h_cur, anchor)
                    if t < total_steps - 1:
                        kj, rj = residual_jacobian_jvp(
                            lambda s: block(s, anchor), h_cur, g_cur, detach_inputs=True, per_token=False
                        )
                        kd, rd = residual_jacobian_direct_fd(
                            lambda s: block.residual_update(s, anchor),
                            h_cur,
                            g_cur,
                            step_size=FD_STEP_SIZE,
                            per_token=False,
                        )
                        kn, rn = residual_jacobian_fd(
                            lambda s: block(s, anchor),
                            h_cur,
                            h_cur + g_cur,
                            g_cur,
                            step_size=2.0 * FD_STEP_SIZE,
                            per_token=False,
                        )
                        dir_k_errs.extend((kd - kj).abs().cpu().tolist())
                        dir_r_errs.extend((rd - rj).abs().cpu().tolist())
                        naive_k_errs.extend((kn - kj).abs().cpu().tolist())
                        naive_r_errs.extend((rn - rj).abs().cpu().tolist())
                    h_cur = h_cur + g_cur

                error_rows.append(
                    {
                        "d_model": d_model,
                        "total_steps": total_steps,
                        "n_pairs": len(dir_k_errs),
                        "direct_fd_kappa_median_err": statistics.median(dir_k_errs),
                        "direct_fd_kappa_max_err": max(dir_k_errs),
                        "direct_fd_rho_median_err": statistics.median(dir_r_errs),
                        "direct_fd_rho_max_err": max(dir_r_errs),
                        "naive_fd_kappa_median_err": statistics.median(naive_k_errs),
                        "naive_fd_kappa_max_err": max(naive_k_errs),
                        "naive_fd_rho_median_err": statistics.median(naive_r_errs),
                        "naive_fd_rho_max_err": max(naive_r_errs),
                    }
                )

                # Separate untimed peak VRAM pass per configuration
                mem_by_cfg: Dict[Tuple[str, int], Tuple[float | None, float | None]] = {}
                for mode, cad in DT_CONFIGS:
                    peak_mib, delta_mib = _measure_peak_vram_mib(
                        torch,
                        device,
                        lambda m=mode, c=cad: _dt_loop(
                            torch,
                            m,
                            c,
                            total_steps,
                            block,
                            anchor,
                            h0,
                            residual_jacobian_jvp,
                            residual_jacobian_direct_fd,
                            residual_jacobian_fd,
                        ),
                    )
                    mem_by_cfg[(mode, cad)] = (peak_mib, delta_mib)

                # Counterbalanced warmup + timed rounds
                buckets: Dict[Tuple[str, int], List[float]] = {cfg: [] for cfg in DT_CONFIGS}
                for phase, n_rounds in (("warmup", warmup), ("timed", repeats)):
                    for rep in range(n_rounds):
                        order = cyclic_order(DT_CONFIGS, f"cuda-dt-v1:{d_model}:{total_steps}:{phase}", rep)
                        for mode, cad in order:
                            torch.manual_seed(seed + 5000 + rep + cad * 100)
                            _, ms = _timed_call(
                                torch,
                                device,
                                lambda m=mode, c=cad: _dt_loop(
                                    torch,
                                    m,
                                    c,
                                    total_steps,
                                    block,
                                    anchor,
                                    h0,
                                    residual_jacobian_jvp,
                                    residual_jacobian_direct_fd,
                                    residual_jacobian_fd,
                                ),
                            )
                            if phase == "timed":
                                buckets[(mode, cad)].append(ms)
                                raw_timings.append(
                                    {
                                        "d_model": d_model,
                                        "n_heads": n_heads,
                                        "d_ff": d_ff,
                                        "total_steps": total_steps,
                                        "batch_size": batch_size,
                                        "seq_len": seq_len,
                                        "mode": mode,
                                        "cadence": cad,
                                        "repeat": rep,
                                        "n_probes": probe_count(cad, total_steps),
                                        "ms": round(ms, 5),
                                    }
                                )

                base_med = statistics.median(buckets[("no_probe", 0)])
                for mode, cad in DT_CONFIGS:
                    vals = buckets[(mode, cad)]
                    med = statistics.median(vals)
                    p95 = percentile(vals, 0.95)
                    n_pr = probe_count(cad, total_steps)
                    be = empirical_breakeven(base_med, med, total_steps, n_pr, cad)
                    peak_mib, delta_mib = mem_by_cfg[(mode, cad)]
                    token_steps_per_s = (batch_size * seq_len * total_steps) / (med / 1000.0)
                    summary_rows.append(
                        {
                            "d_model": d_model,
                            "n_heads": n_heads,
                            "params": param_count,
                            "total_steps": total_steps,
                            "batch_size": batch_size,
                            "seq_len": seq_len,
                            "mode": mode,
                            "cadence": cad,
                            "n_probes": n_pr,
                            "repeats": len(vals),
                            "median_ms": round(med, 5),
                            "p95_ms": round(p95, 5),
                            "added_ms": round(med - base_med, 5),
                            "added_pct": round((med / base_med - 1.0) * 100.0, 3),
                            "latency_ratio": round(be["latency_ratio"], 4),
                            "c_probe_emp": round(be["c_probe_emp"], 4),
                            "alpha_emp": round(be["alpha_emp"], 4),
                            "breakeven_ratio_emp": round(be["breakeven_ratio_emp"], 4),
                            "token_steps_per_s": round(token_steps_per_s, 1),
                            "peak_vram_mib": round(peak_mib, 3) if peak_mib is not None else "",
                            "delta_vram_mib": round(delta_mib, 3) if delta_mib is not None else "",
                        }
                    )

            del block, anchor, h0
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return {
        "raw_timings": raw_timings,
        "summary": summary_rows,
        "numerical_errors": error_rows,
    }


def run_exact_jacobian_wall(
    device,
    dims: Sequence[int],
    seq_len: int = 16,
    warmup: int = 3,
    repeats: int = 10,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Verify Table 1's O(D^2) full Jacobian wall against exact JVP and direct-G FD."""
    import torch
    from jgar.model import RecurrentTransformerBlock
    from jgar.probes import residual_jacobian_direct_fd, residual_jacobian_jvp

    rows: List[Dict[str, Any]] = []
    for d_model in dims:
        n_heads = 4 if d_model <= 128 else 8
        d_ff = 4 * d_model
        state_dim = seq_len * d_model
        torch.manual_seed(seed + d_model)
        block = RecurrentTransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=0.0)
        block = block.to(device).eval().requires_grad_(False)
        anchor = torch.randn(1, seq_len, d_model, device=device)
        h = anchor.clone()

        with torch.no_grad():
            g0 = block.residual_update(h, anchor)
            u_hat = g0.reshape(-1) / g0.reshape(-1).norm().clamp_min(1e-6)
            kj, rj = residual_jacobian_jvp(lambda s: block(s, anchor), h, g0, detach_inputs=True, per_token=False)
            kd, rd = residual_jacobian_direct_fd(
                lambda s: block.residual_update(s, anchor), h, g0, step_size=FD_STEP_SIZE, per_token=False
            )

        def _exact_jac_probe():
            def flat_g(x_flat):
                return block.residual_update(x_flat.view(1, seq_len, d_model), anchor).reshape(-1)

            jac = torch.func.jacrev(flat_g, chunk_size=128)(h.reshape(-1))
            w_g = jac @ u_hat
            return w_g.norm(), (u_hat * w_g).sum()

        # Verify numerical agreement against full Jacobian
        jac_status = "ok"
        k_jac = r_jac = float("nan")
        jac_vs_jvp_k = jac_vs_jvp_r = fd_vs_jac_k = fd_vs_jac_r = float("nan")
        try:
            with torch.no_grad():
                k_t, r_t = _exact_jac_probe()
            k_jac, r_jac = float(k_t.item()), float(r_t.item())
            jac_vs_jvp_k = abs(k_jac - float(kj.item()))
            jac_vs_jvp_r = abs(r_jac - float(rj.item()))
            fd_vs_jac_k = abs(float(kd.item()) - k_jac)
            fd_vs_jac_r = abs(float(rd.item()) - r_jac)
        except RuntimeError as exc:
            jac_status = f"oom_or_err:{type(exc).__name__}"

        # Benchmark single-step latency and peak VRAM for each method
        methods = [
            ("no_probe", lambda: block.residual_update(h, anchor)),
            (
                "direct_g_fd",
                lambda: residual_jacobian_direct_fd(
                    lambda s: block.residual_update(s, anchor), h, g0, step_size=FD_STEP_SIZE, per_token=False
                ),
            ),
            (
                "exact_jvp",
                lambda: residual_jacobian_jvp(lambda s: block(s, anchor), h, g0, detach_inputs=True, per_token=False),
            ),
            ("exact_jacobian", _exact_jac_probe),
        ]

        timings_ms: Dict[str, float] = {}
        peak_vram: Dict[str, float | None] = {}
        delta_vram: Dict[str, float | None] = {}
        for name, fn in methods:
            if name == "exact_jacobian" and jac_status != "ok":
                timings_ms[name] = float("nan")
                peak_vram[name] = None
                delta_vram[name] = None
                continue
            with torch.no_grad():
                p_mib, d_mib = _measure_peak_vram_mib(torch, device, fn)
                peak_vram[name] = p_mib
                delta_vram[name] = d_mib
                for _ in range(warmup):
                    _timed_call(torch, device, fn)
                samples = [_timed_call(torch, device, fn)[1] for _ in range(repeats)]
                timings_ms[name] = statistics.median(samples)

        rows.append(
            {
                "d_model": d_model,
                "seq_len": seq_len,
                "state_dim": state_dim,
                "jacobian_elements": state_dim * state_dim,
                "jacobian_fp32_mib": round((state_dim * state_dim * 4) / (1024.0 * 1024.0), 3),
                "status": jac_status,
                "no_probe_ms": round(timings_ms["no_probe"], 5),
                "direct_g_fd_ms": round(timings_ms["direct_g_fd"], 5),
                "exact_jvp_ms": round(timings_ms["exact_jvp"], 5),
                "exact_jacobian_ms": round(timings_ms["exact_jacobian"], 5) if jac_status == "ok" else "",
                "jac_over_jvp_ratio": (
                    round(timings_ms["exact_jacobian"] / timings_ms["exact_jvp"], 2)
                    if jac_status == "ok" and timings_ms["exact_jvp"] > 0
                    else ""
                ),
                "jac_over_fd_ratio": (
                    round(timings_ms["exact_jacobian"] / timings_ms["direct_g_fd"], 2)
                    if jac_status == "ok" and timings_ms["direct_g_fd"] > 0
                    else ""
                ),
                "direct_g_fd_delta_vram_mib": (
                    round(delta_vram["direct_g_fd"], 3) if delta_vram["direct_g_fd"] is not None else ""
                ),
                "exact_jvp_delta_vram_mib": (
                    round(delta_vram["exact_jvp"], 3) if delta_vram["exact_jvp"] is not None else ""
                ),
                "exact_jacobian_delta_vram_mib": (
                    round(delta_vram["exact_jacobian"], 3) if delta_vram["exact_jacobian"] is not None else ""
                ),
                "exact_jacobian_peak_vram_mib": (
                    round(peak_vram["exact_jacobian"], 3) if peak_vram["exact_jacobian"] is not None else ""
                ),
                "kappa_exact_jac": round(k_jac, 7) if jac_status == "ok" else "",
                "kappa_jvp_vs_jac_abs_err": jac_vs_jvp_k if jac_status == "ok" else "",
                "rho_jvp_vs_jac_abs_err": jac_vs_jvp_r if jac_status == "ok" else "",
                "kappa_fd_vs_jac_abs_err": fd_vs_jac_k if jac_status == "ok" else "",
                "rho_fd_vs_jac_abs_err": fd_vs_jac_r if jac_status == "ok" else "",
            }
        )
        del block, anchor, h, g0
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return rows


def run_track_e_cuda(
    device,
    lengths: Sequence[int],
    seeds: Sequence[int],
    warmup: int,
    repeats: int,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Study 2B: Direct Track E replication of PR #24 on CUDA (L in {256, 512, 1024})."""
    import torch
    from jgar.lm import JGARLMConfig, JGARLanguageModel
    from jgar.probes import residual_jacobian_direct_fd, residual_jacobian_jvp

    raw_timings: List[Dict[str, Any]] = []
    seed_summaries: List[Dict[str, Any]] = []
    agg_summaries: List[Dict[str, Any]] = []
    error_summaries: List[Dict[str, Any]] = []
    integrity_rows: List[Dict[str, Any]] = []

    def _lm_diag(mode: str, model, anchor, h, g):
        if mode == "exact_jvp":
            return residual_jacobian_jvp(lambda s: model.core(s, anchor), h, g, per_token=True)
        if mode == "direct_fd":
            return residual_jacobian_direct_fd(
                lambda s: model.core.residual_update(s, anchor), h, g, step_size=FD_STEP_SIZE, per_token=True
            )
        if mode == "residual_only":
            return (g.norm(dim=-1) / (h.norm(dim=-1) + 1e-6),)
        if mode == "random_probe":
            shape = h.shape[:2]
            kw = {"device": h.device, "dtype": h.dtype}
            return (
                torch.exp(torch.randn(shape, **kw) * 0.25),
                torch.randn(shape, **kw) * 0.25,
                torch.exp(torch.randn(shape, **kw) * 0.25),
            )
        raise ValueError(mode)

    def _lm_loop(mode: str, cad: int, model, anchor, h0):
        h = h0
        out = []
        for t in range(TRACK_E_STEPS):
            g = model.core.residual_update(h, anchor)
            if scheduled(t, cad, TRACK_E_STEPS):
                out.append((t, _lm_diag(mode, model, anchor, h, g)))
            h = h + g
        return h, out

    with torch.no_grad():
        for seed in seeds:
            torch.manual_seed(seed)
            cfg = JGARLMConfig(
                vocab_size=256,
                d_model=32 if smoke else 256,
                n_heads=4 if smoke else 8,
                d_ff=64 if smoke else 1024,
                max_seq_len=max(1024, max(lengths)),
                n_prelude_layers=0,
                n_recurrent_layers=1,
                max_steps=TRACK_E_STEPS,
                mode="fixed",
                dropout=0.0,
            )
            cpu_model = JGARLanguageModel(cfg).eval().requires_grad_(False)
            gen = torch.Generator().manual_seed(seed + 10000)
            tokens = torch.randint(0, 256, (1, max(1024, max(lengths))), generator=gen)

            for length in lengths:
                anchor_cpu = cpu_model.prelude_norm(
                    cpu_model.token_emb(tokens[:, :length]) + cpu_model.pos_emb(torch.arange(length).unsqueeze(0))
                )
                model = copy.deepcopy(cpu_model).to(device).eval().requires_grad_(False)
                anchor = anchor_cpu.to(device)
                h0 = anchor.clone()

                # Untimed per-token numerical comparison across steps 0..4 (cadence 1)
                h_cur = h0.clone()
                k_errs: List[float] = []
                r_errs: List[float] = []
                for t in range(TRACK_E_STEPS):
                    g_cur = model.core.residual_update(h_cur, anchor)
                    if t < TRACK_E_STEPS - 1:
                        kf, rf = _lm_diag("direct_fd", model, anchor, h_cur, g_cur)
                        kj, rj = _lm_diag("exact_jvp", model, anchor, h_cur, g_cur)
                        ke = (kf - kj).abs().cpu().flatten().tolist()
                        re = (rf - rj).abs().cpu().flatten().tolist()
                        if not all(math.isfinite(x) for x in ke + re):
                            raise ValueError("Non-finite Track E numerical comparison")
                        k_errs.extend(ke)
                        r_errs.extend(re)
                    h_cur = h_cur + g_cur
                error_summaries.append(
                    {
                        "backend": str(device.type),
                        "seed": seed,
                        "length": length,
                        "cadence": 1,
                        "n_token_steps": len(k_errs),
                        "kappa_abs_error_median": statistics.median(k_errs),
                        "kappa_abs_error_max": max(k_errs),
                        "rho_abs_error_median": statistics.median(r_errs),
                        "rho_abs_error_max": max(r_errs),
                    }
                )

                # Separate untimed peak VRAM measurement per config
                mem_by_cfg: Dict[Tuple[str, int], Tuple[float | None, float | None]] = {}
                for mode, cad in TRACK_E_CONFIGS:
                    mem_by_cfg[(mode, cad)] = _measure_peak_vram_mib(
                        torch, device, lambda m=mode, c=cad: _lm_loop(m, c, model, anchor, h0)
                    )

                # Counterbalanced warmup + timed rounds matching PR #24 Latin square
                buckets: Dict[Tuple[str, int], List[float]] = {cfg_k: [] for cfg_k in TRACK_E_CONFIGS}
                first_states: Dict[Tuple[str, int], Tuple[Any, int]] = {}
                for phase, n_rounds in (("warmup", warmup), ("timed", repeats)):
                    for rep in range(n_rounds):
                        order = cyclic_order(
                            TRACK_E_CONFIGS, f"track-e-cuda-v1:{seed}:{length}:{device.type}:{phase}", rep
                        )
                        for mode, cad in order:
                            torch.manual_seed(seed + 20000 + 1000 * cad + rep + (0 if phase == "warmup" else 100))
                            (final_h, diags), ms = _timed_call(
                                torch, device, lambda m=mode, c=cad: _lm_loop(m, c, model, anchor, h0)
                            )
                            if phase == "timed":
                                buckets[(mode, cad)].append(ms)
                                raw_timings.append(
                                    {
                                        "backend": str(device.type),
                                        "seed": seed,
                                        "length": length,
                                        "mode": mode,
                                        "cadence": cad,
                                        "repeat": rep,
                                        "steps": TRACK_E_STEPS,
                                        "probe_count": probe_count(cad, TRACK_E_STEPS),
                                        "ms": round(ms, 5),
                                        "status": "ok",
                                    }
                                )
                                if rep == 0:
                                    first_states[(mode, cad)] = (final_h.detach().clone(), len(diags))
                        if phase == "timed" and rep == 0:
                            base_h = first_states[("no_probe", 0)][0]
                            for (mode, cad), (res_h, n_d) in first_states.items():
                                max_delta = float((res_h - base_h).abs().max().cpu().item())
                                expected_n = probe_count(cad, TRACK_E_STEPS)
                                integrity_rows.append(
                                    {
                                        "backend": str(device.type),
                                        "seed": seed,
                                        "length": length,
                                        "mode": mode,
                                        "cadence": cad,
                                        "final_state_max_delta": max_delta,
                                        "probe_count": n_d,
                                        "expected_probe_count": expected_n,
                                        "parity_ok": (max_delta == 0.0 and n_d == expected_n),
                                    }
                                )
                            first_states.clear()

                base_med = statistics.median(buckets[("no_probe", 0)])
                for mode, cad in TRACK_E_CONFIGS:
                    vals = buckets[(mode, cad)]
                    med = statistics.median(vals)
                    p95 = percentile(vals, 0.95)
                    peak_mib, delta_mib = mem_by_cfg[(mode, cad)]
                    seed_summaries.append(
                        {
                            "backend": str(device.type),
                            "seed": seed,
                            "length": length,
                            "mode": mode,
                            "cadence": cad,
                            "n": len(vals),
                            "median_ms": med,
                            "p95_ms": p95,
                            "added_ms": med - base_med,
                            "added_pct": (med / base_med - 1.0) * 100.0,
                            "peak_vram_mib": peak_mib if peak_mib is not None else "",
                            "delta_vram_mib": delta_mib if delta_mib is not None else "",
                        }
                    )

                del model, anchor, h0
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    # Aggregate across seeds (matching PR #24 summary.csv: mean and sample SD of per-seed medians)
    for length in lengths:
        for mode, cad in TRACK_E_CONFIGS:
            sub = [r for r in seed_summaries if r["length"] == length and r["mode"] == mode and r["cadence"] == cad]
            meds = [float(r["median_ms"]) for r in sub]
            p95s = [float(r["p95_ms"]) for r in sub]
            adds = [float(r["added_ms"]) for r in sub]
            pcts = [float(r["added_pct"]) for r in sub]
            peaks = [float(r["peak_vram_mib"]) for r in sub if r["peak_vram_mib"] != ""]
            deltas = [float(r["delta_vram_mib"]) for r in sub if r["delta_vram_mib"] != ""]
            agg_summaries.append(
                {
                    "backend": str(device.type),
                    "length": length,
                    "mode": mode,
                    "cadence": cad,
                    "n_seeds": len(sub),
                    "median_ms_mean": round(statistics.mean(meds), 5),
                    "median_ms_sd": round(statistics.stdev(meds), 5) if len(meds) > 1 else 0.0,
                    "p95_ms_mean": round(statistics.mean(p95s), 5),
                    "added_ms_mean": round(statistics.mean(adds), 5),
                    "added_pct_mean": round(statistics.mean(pcts), 3),
                    "peak_vram_mib_mean": round(statistics.mean(peaks), 3) if peaks else "",
                    "delta_vram_mib_mean": round(statistics.mean(deltas), 3) if deltas else "",
                }
            )

    return {
        "raw_timings": raw_timings,
        "seed_summary": seed_summaries,
        "summary": agg_summaries,
        "error_summary": error_summaries,
        "integrity": integrity_rows,
    }


def collect_sanitized_env(device, args: argparse.Namespace) -> Dict[str, Any]:
    """Collect hardware/software provenance without leaking hostnames, usernames, or internal paths."""
    import torch

    gpu_info: Dict[str, Any] = {}
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        gpu_info = {
            "gpu_name": props.name,
            "total_vram_gb": round(props.total_memory / (1024.0**3), 2),
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "compute_capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
        }
    return {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": _git_sha(),
        "device": str(device.type),
        "gpu": gpu_info,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "os": platform.system(),
        "machine": platform.machine(),
        "smoke": bool(args.smoke),
        "fd_step_size": FD_STEP_SIZE,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="Output directory for JSON/CSV telemetry.")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--dims", default="64,128,256,512")
    p.add_argument("--depths", default="4,8,16")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--jac-seq-len", type=int, default=16)
    p.add_argument("--lengths", default="256,512,1024")
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--smoke", action="store_true", help="Fast tiny CPU/CUDA verification smoke run.")
    p.add_argument("--skip-scaling", action="store_true")
    p.add_argument("--skip-track-e", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import torch

    torch.set_default_dtype(torch.float32)
    device = _resolve_device(args.device)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        dims = [16]
        depths = [4]
        batch_size, seq_len, jac_seq_len = 2, 8, 4
        lengths = [16]
        seeds = [1]
        warmup, repeats = 1, 2
    else:
        dims = [int(x) for x in args.dims.split(",") if x.strip()]
        depths = [int(x) for x in args.depths.split(",") if x.strip()]
        batch_size, seq_len, jac_seq_len = args.batch_size, args.seq_len, args.jac_seq_len
        lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        warmup, repeats = args.warmup, args.repeats

    env = collect_sanitized_env(device, args)
    payload: Dict[str, Any] = {"environment": env}

    if not args.skip_scaling:
        print(f"[Study 2A] Running D={dims} x T={depths} scaling on {device.type}...")
        dt_res = run_dt_scaling(
            device=device,
            dims=dims,
            depths=depths,
            batch_size=batch_size,
            seq_len=seq_len,
            warmup=warmup,
            repeats=repeats,
            seed=42,
        )
        payload["study_2a_dt_scaling"] = {
            "summary": dt_res["summary"],
            "numerical_errors": dt_res["numerical_errors"],
            "n_raw_timings": len(dt_res["raw_timings"]),
        }
        _write_csv(out_dir / "study_2a_dt_summary.csv", dt_res["summary"], list(dt_res["summary"][0].keys()))
        _write_csv(
            out_dir / "study_2a_dt_errors.csv",
            dt_res["numerical_errors"],
            list(dt_res["numerical_errors"][0].keys()),
        )
        _write_csv(
            out_dir / "study_2a_dt_timings.csv",
            dt_res["raw_timings"],
            list(dt_res["raw_timings"][0].keys()),
        )

        print(f"[Study 2A-Jac] Running exact Jacobian wall for D={dims}, L={jac_seq_len}...")
        jac_rows = run_exact_jacobian_wall(
            device=device,
            dims=dims,
            seq_len=jac_seq_len,
            warmup=min(3, warmup),
            repeats=min(10, repeats),
            seed=42,
        )
        payload["study_2a_exact_jacobian"] = jac_rows
        _write_csv(out_dir / "study_2a_exact_jacobian.csv", jac_rows, list(jac_rows[0].keys()))

    if not args.skip_track_e:
        print(f"[Study 2B] Running Track E CUDA sweep for L={lengths}, seeds={seeds} on {device.type}...")
        te_res = run_track_e_cuda(
            device=device,
            lengths=lengths,
            seeds=seeds,
            warmup=warmup,
            repeats=repeats,
            smoke=args.smoke,
        )
        all_parity_ok = all(r["parity_ok"] for r in te_res["integrity"])
        payload["study_2b_track_e_cuda"] = {
            "summary": te_res["summary"],
            "error_summary": te_res["error_summary"],
            "n_raw_timings": len(te_res["raw_timings"]),
            "n_integrity_checks": len(te_res["integrity"]),
            "all_parity_ok": all_parity_ok,
        }
        _write_csv(out_dir / "study_2b_track_e_summary.csv", te_res["summary"], list(te_res["summary"][0].keys()))
        _write_csv(
            out_dir / "study_2b_track_e_seed_summary.csv",
            te_res["seed_summary"],
            list(te_res["seed_summary"][0].keys()),
        )
        _write_csv(
            out_dir / "study_2b_track_e_errors.csv",
            te_res["error_summary"],
            list(te_res["error_summary"][0].keys()),
        )
        _write_csv(
            out_dir / "study_2b_track_e_timings.csv",
            te_res["raw_timings"],
            list(te_res["raw_timings"][0].keys()),
        )
        (out_dir / "study_2b_track_e_integrity.json").write_text(json.dumps(te_res["integrity"], indent=2) + "\n")

    (out_dir / "systems_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved CUDA systems benchmark artifacts to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
