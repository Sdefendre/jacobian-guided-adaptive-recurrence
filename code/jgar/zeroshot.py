"""Track A: Zero-Shot Test-Time Stopping (No Learned Halting Gate).

Evaluates threshold/hysteresis early-exit rules directly on frozen weight-tied
recurrent backbones (trained with uniform anytime supervision and zero halting
controller parameters or KL priors), yielding exact within-checkpoint paired
compute-quality Pareto frontiers across:

  - Static uniform depth (`fixed_step`)
  - Non-adaptive random stopping (`random_exit`)
  - Residual state-change progress (`delta`, plus `max_cell_delta` on Maze)
  - Output-confidence early exit (`entropy`, `max_cell_entropy`, `logit_kl`)
  - Proposition 2 residual-operator sensitivity (`kappa_g`, `kappa_g_contractive`,
    `max_cell_kappa_g`, `kappa_g_rel`, `abs_rayleigh_g`) via zero-cancellation
    direct-G finite differences (`residual_jacobian_direct_fd`).

Also includes:
  - FLOP-adjusted effective core-pass accounting (charging probe passes on all
    probed steps t < T_max, with optional cadence m >= 1).
  - True causal state-freezing verification on Tier 3 LM (freezing h_i^(t_i) in
    place so later tokens attend to frozen early-exited KV states).

Pure-Python frontier utilities (interpolation, AUC, effective core passes) run
with zero PyTorch or matplotlib dependencies so CI stays lightweight.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Pure-Python Frontier Utilities (zero external dependencies)
# ---------------------------------------------------------------------------


def stopping_steps_pure_python(
    scores: Sequence[Sequence[float]],
    threshold: float,
    probe_cadence: int = 0,
) -> List[int]:
    """Return 1-indexed stopping step per item: first probed t with score <= threshold, else T.

    When ``probe_cadence > 1``, probes execute only on 0-indexed steps ``t % probe_cadence == 0``
    for ``t < T - 1`` (stopping at the final step ``T - 1`` is forced without a probe), so
    unprobed intermediate steps cannot trigger an early exit. Scores of ``+inf`` always forbid
    early halting even if ``threshold == +inf``.
    """
    steps: List[int] = []
    for row in scores:
        t_max = len(row)
        chosen = t_max
        for idx, val in enumerate(row):
            if probe_cadence > 1 and idx < t_max - 1 and (idx % probe_cadence) != 0:
                continue
            if val < float("inf") and val <= threshold:
                chosen = idx + 1
                break
        steps.append(chosen)
    return steps


def effective_core_passes_for_step(step: int, max_steps: int, probe_cadence: int = 0) -> float:
    """Exact recurrent-core forward passes executed by an item halting at `step`.

    - `probe_cadence == 0`: no Jacobian probe (`fixed_step`, `delta`, `entropy`, `logit_kl`).
      Cost is `step` core passes.
    - `probe_cadence >= 1`: probes execute on 0-indexed steps `t % cadence == 0` for `t < max_steps - 1`
      (we never need to probe at the forced final step `t == max_steps - 1`).
      Each probed step adds 1 perturbed residual-operator pass.
    """
    if step < 1 or step > max_steps:
        raise ValueError(f"step={step} out of [1, {max_steps}]")
    if probe_cadence <= 0:
        return float(step)
    probed_steps = min(step, max_steps - 1)
    n_probes = (probed_steps + probe_cadence - 1) // probe_cadence if probed_steps > 0 else 0
    return float(step + n_probes)


# Key under which `evaluate_rule_pareto_curve` stores the cadence-2 frontier swept with halting
# restricted to probed steps. Rows written before that sweep existed carry only the dense
# every-step `mean_core_passes_m2` columns it replaced.
SPARSE_CADENCE_CURVE_KEY = "curve_m2"
RULE_SPLIT_KEYS: Tuple[str, ...] = ("id_rules", "ood_rules", "rules")


def _legacy_sparse_cadence_rules(
    row: Dict[str, object],
    split_keys: Sequence[str] = RULE_SPLIT_KEYS,
) -> List[str]:
    """Return `split.rule` paths in one result row that predate the sparse-cadence halting fix.

    A probing rule (`probe_cadence >= 1`) must carry `SPARSE_CADENCE_CURVE_KEY`; without it the
    only cadence-2 numbers on hand are the dense-sweep ones that halt on unprobed steps.
    """
    stale: List[str] = []
    for split in split_keys:
        rules = row.get(split)
        if not isinstance(rules, dict):
            continue
        for name in sorted(rules):
            entry = rules[name]
            if not isinstance(entry, dict):
                continue
            if (entry.get("probe_cadence") or 0) >= 1 and SPARSE_CADENCE_CURVE_KEY not in entry:
                stale.append(f"{split}.{name}")
    return stale


def require_sparse_cadence_curves(
    label: str,
    rows: Sequence[Dict[str, object]],
    split_keys: Sequence[str] = RULE_SPLIT_KEYS,
) -> None:
    """Refuse result rows that predate the sparse-cadence halting fix, whether legacy or mixed.

    Raises ValueError naming the first offending seed and its rules, so stale m=2 numbers are
    never counted as finished work nor re-reported from the dense curve.
    """
    for row in rows:
        stale = _legacy_sparse_cadence_rules(row, split_keys)
        if stale:
            raise ValueError(
                f"{label}: seed {row.get('seed')} predates the sparse-cadence stopping fix "
                f"({', '.join(stale)} carry no '{SPARSE_CADENCE_CURVE_KEY}'); re-run these seeds"
            )


def _deduplicate_sorted_curve(
    curve: Sequence[Dict[str, float]],
    x_key: str,
    y_key: str,
) -> List[Tuple[float, float]]:
    """Sort curve points by x ascending and average any exact-x ties (unbiased)."""
    pts = sorted((float(p[x_key]), float(p[y_key])) for p in curve if math.isfinite(p[x_key]) and math.isfinite(p[y_key]))
    if not pts:
        return []
    merged: List[Tuple[float, float]] = []
    cur_x, sum_y, cnt = pts[0][0], pts[0][1], 1
    for x, y in pts[1:]:
        if abs(x - cur_x) <= 1e-12:
            sum_y += y
            cnt += 1
        else:
            merged.append((cur_x, sum_y / cnt))
            cur_x, sum_y, cnt = x, y, 1
    merged.append((cur_x, sum_y / cnt))
    return merged


def interpolate_frontier(
    curve: Sequence[Dict[str, float]],
    target_x: float,
    x_key: str = "mean_steps",
    y_key: str = "metric",
) -> Optional[float]:
    """Linearly interpolate y(target_x) on a sorted (x, y) Pareto frontier.

    Returns None if target_x lies strictly outside the achieved [min_x, max_x] range
    (beyond 1e-9 tolerance) so out-of-range extrapolation is never silently fabricated.
    """
    pts = _deduplicate_sorted_curve(curve, x_key=x_key, y_key=y_key)
    if not pts:
        return None
    if target_x < pts[0][0] - 1e-9 or target_x > pts[-1][0] + 1e-9:
        return None
    if target_x <= pts[0][0]:
        return pts[0][1]
    if target_x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 <= target_x <= x1:
            if x1 - x0 <= 1e-12:
                return 0.5 * (y0 + y1)
            alpha = (target_x - x0) / (x1 - x0)
            return y0 + alpha * (y1 - y0)
    return pts[-1][1]


def compute_frontier_auc(
    curve: Sequence[Dict[str, float]],
    x_low: float,
    x_high: float,
    x_key: str = "mean_steps",
    y_key: str = "metric",
) -> Optional[float]:
    """Compute normalized trapezoidal average y over [x_low, x_high].

    Equals (1 / (x_high - x_low)) * integral_{x_low}^{x_high} y(x) dx.
    Returns None if the curve does not cover [x_low, x_high].
    """
    if x_high <= x_low:
        raise ValueError("Require x_high > x_low")
    y_lo = interpolate_frontier(curve, x_low, x_key=x_key, y_key=y_key)
    y_hi = interpolate_frontier(curve, x_high, x_key=x_key, y_key=y_key)
    if y_lo is None or y_hi is None:
        return None
    pts = _deduplicate_sorted_curve(curve, x_key=x_key, y_key=y_key)
    interior = [(x, y) for x, y in pts if x_low < x < x_high]
    segment = [(x_low, y_lo)] + interior + [(x_high, y_hi)]
    area = 0.0
    for (x0, y0), (x1, y1) in zip(segment[:-1], segment[1:]):
        area += 0.5 * (y0 + y1) * (x1 - x0)
    return area / (x_high - x_low)


# ---------------------------------------------------------------------------
# PyTorch Anytime Training & Vectorized Zero-Shot Evaluation
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn.functional as F
    from torch import Tensor

    from .lm import JGARLMConfig, JGARLanguageModel
    from .maze import JGARGridMazeConfig, JGARGridMazeModel, MazeExample, generate_maze_dataset
    from .probes import residual_jacobian_direct_fd

    def _spearman_corr_list(x: Sequence[float], y: Sequence[float]) -> float:
        """Pure-Python Spearman rank correlation with average-rank tie handling."""
        n = len(x)
        if n < 2 or len(y) != n:
            return 0.0

        def _ranks(vals: Sequence[float]) -> List[float]:
            order = sorted(range(n), key=lambda i: vals[i])
            ranks = [0.0] * n
            i = 0
            while i < n:
                j = i
                while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                    j += 1
                avg_rank = 0.5 * (i + j) + 1.0
                for k in range(i, j + 1):
                    ranks[order[k]] = avg_rank
                i = j + 1
            return ranks

        rx = _ranks(x)
        ry = _ranks(y)
        mx = sum(rx) / n
        my = sum(ry) / n
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
        dy = math.sqrt(sum((b - my) ** 2 for b in ry))
        if dx <= 1e-12 or dy <= 1e-12:
            return 0.0
        return num / (dx * dy)

    def _mask_unprobed_scores(scores: Tensor, probe_cadence: int) -> Tensor:
        """Mask unprobed steps to +inf when `probe_cadence > 1`."""
        t_max = scores.shape[1]
        if probe_cadence <= 1 or t_max <= 1:
            return scores
        unprobed = [t for t in range(t_max) if t == t_max - 1 or (t % probe_cadence) != 0]
        if not unprobed:
            return scores
        masked = scores.clone()
        masked[:, unprobed] = float("inf")
        return masked

    def _build_threshold_grid(
        scores: Tensor,
        num_quantiles: int = 100,
        masked_columns: bool = False,
    ) -> List[float]:
        """Build a dense sorted threshold grid spanning all achievable budgets.

        `masked_columns` is set only for sparse-cadence sweeps, where `_mask_unprobed_scores`
        blanks whole columns and the endpoint quantiles must come from the outermost columns that
        still hold finite scores. Unmasked (no-probe and cadence m=1) sweeps keep the first and
        last step as endpoints, so their grids are unchanged for rules that are +inf at step 1
        (`logit_kl`) or at the final step.
        """
        flat = scores.reshape(-1)
        finite = flat[torch.isfinite(flat)]
        if finite.numel() == 0:
            return [float("-inf"), float("inf")]
        # Subsample if very large (e.g. LM 49k * 6 tokens) deterministically for fast quantile calculation
        if finite.numel() > 100_000:
            stride = max(1, finite.numel() // 100_000)
            finite_sub = finite[::stride]
        else:
            finite_sub = finite
        qs = torch.linspace(0.0, 1.0, steps=num_quantiles, dtype=torch.float64)
        q_vals = torch.quantile(finite_sub.to(torch.float64), qs).tolist()

        # Also add per-step quantiles of the first and last active steps so endpoints resolve smoothly
        if masked_columns:
            finite_cols = [c for c in range(scores.shape[1]) if torch.isfinite(scores[:, c]).any().item()]
            extra_cols = sorted({finite_cols[0], finite_cols[-1]}) if finite_cols else []
        else:
            extra_cols = [0, scores.shape[1] - 1]
        extra: List[float] = []
        for col_idx in extra_cols:
            col = scores[:, col_idx]
            col_fin = col[torch.isfinite(col)]
            if col_fin.numel() > 0:
                cqs = torch.linspace(0.0, 1.0, steps=25, dtype=torch.float64)
                extra.extend(torch.quantile(col_fin.to(torch.float64), cqs).tolist())

        # Include exact endpoints: below min (never halt early -> T_max) and above max (halt asap)
        min_v = float(finite.min().item())
        max_v = float(finite.max().item())
        all_t = sorted(set([min_v - 1.0] + q_vals + extra + [max_v + 1.0]))
        return all_t

    def evaluate_rule_pareto_curve(
        scores: Tensor,
        step_values: Tensor,
        difficulty: Optional[Tensor] = None,
        probe_cadence: int = 0,
        target_budgets: Sequence[float] = (),
        auc_range: Tuple[float, float] = (2.0, 6.0),
        num_quantiles: int = 100,
        max_spearman_items: int = 4096,
        secondary_step_values: Optional[Tensor] = None,
    ) -> Dict[str, object]:
        """Vectorized zero-shot stopping sweep over a single rule's score matrix.

        Args:
            scores: Tensor of shape (N, T) on CPU (float32/64). Smaller = more ready to halt.
                Use +inf to forbid halting at a specific (item, step), e.g., rho_G > 0.
            step_values: Primary per-item per-step metric Tensor of shape (N, T),
                e.g. exact-match binary indicator {0, 1} on Maze or per-token NLL on LM.
            difficulty: Optional per-item ground-truth difficulty Tensor of shape (N,)
                (BFS depth d*(x) on Maze, or final-step surprisal on LM).
            probe_cadence: 0 if zero extra probe passes; m >= 1 if direct-G FD probe runs
                every m steps (never on the forced final step T). When m > 1, unprobed steps
                cannot trigger early halting.
            target_budgets: Target mean-step budgets T* at which to evaluate interpolated
                metric and difficulty Spearman correlation.
            auc_range: (T_low, T_high) range for normalized trapezoidal AUC.
            secondary_step_values: Optional secondary metric Tensor (N, T) (e.g., cell acc).
        """
        scores_cpu = scores.detach().to("cpu", dtype=torch.float64)
        vals_cpu = step_values.detach().to("cpu", dtype=torch.float64)
        sec_cpu = secondary_step_values.detach().to("cpu", dtype=torch.float64) if secondary_step_values is not None else None
        diff_cpu = difficulty.detach().to("cpu", dtype=torch.float64) if difficulty is not None else None

        n_items, t_max = scores_cpu.shape
        step_idx = torch.arange(1, t_max + 1, dtype=torch.int64).unsqueeze(0)  # (1, T)
        item_idx = torch.arange(n_items, dtype=torch.int64)
        t_fill = torch.full((n_items, t_max), t_max, dtype=torch.int64)

        def _sweep(cadence: int, track_budgets: Sequence[float]) -> Tuple[List[Dict[str, float]], Dict[float, Tuple[float, float, Tensor]]]:
            active_scores = _mask_unprobed_scores(scores_cpu, cadence)
            pass_lut = torch.tensor(
                [effective_core_passes_for_step(s, t_max, probe_cadence=cadence) for s in range(1, t_max + 1)],
                dtype=torch.float64,
            )
            pts: List[Dict[str, float]] = []
            best: Dict[float, Tuple[float, float, Tensor]] = {}
            for tau in _build_threshold_grid(
                active_scores, num_quantiles=num_quantiles, masked_columns=cadence > 1
            ):
                hit = (active_scores < float("inf")) & (active_scores <= tau)
                stop_steps = torch.where(hit, step_idx, t_fill).min(dim=1).values  # (N,) in [1..T]
                stop_zero = stop_steps - 1
                mean_steps = float(stop_steps.to(torch.float64).mean().item())
                mean_passes = float(pass_lut[stop_zero].mean().item())
                metric = float(vals_cpu[item_idx, stop_zero].mean().item())

                pt: Dict[str, float] = {
                    "threshold": float(tau),
                    "mean_steps": round(mean_steps, 6),
                    "mean_core_passes": round(mean_passes, 6),
                    "metric": round(metric, 6),
                }
                if sec_cpu is not None:
                    pt["secondary_metric"] = round(float(sec_cpu[item_idx, stop_zero].mean().item()), 6)
                pts.append(pt)

                for b in track_budgets:
                    err = abs(mean_steps - b)
                    prev = best.get(b)
                    if prev is None or err < prev[0]:
                        best[b] = (err, float(tau), stop_steps)
            return pts, best

        curve, best_threshold_per_budget = _sweep(probe_cadence, target_budgets)
        if probe_cadence <= 0 or probe_cadence == 2:
            curve_m2 = curve
        else:
            # Sparse cadence m=2 must evaluate halting only on probed steps t % 2 == 0 (plus forced T)
            curve_m2, _ = _sweep(2, ())

        # Interpolate primary metric & compute difficulty alignment at each target budget
        at_budget: Dict[str, Dict[str, Optional[float]]] = {}
        for b in target_budgets:
            key = f"{b:.1f}"
            interp_m = interpolate_frontier(curve, b, x_key="mean_steps", y_key="metric")
            interp_sec = (
                interpolate_frontier(curve, b, x_key="mean_steps", y_key="secondary_metric")
                if sec_cpu is not None
                else None
            )
            interp_passes = interpolate_frontier(curve, b, x_key="mean_steps", y_key="mean_core_passes")
            interp_flop_m = interpolate_frontier(curve, b, x_key="mean_core_passes", y_key="metric")
            interp_flop_m2 = interpolate_frontier(curve_m2, b, x_key="mean_core_passes", y_key="metric")

            rho = None
            closest_tau = None
            closest_steps = None
            if b in best_threshold_per_budget:
                _, closest_tau, st_tensor = best_threshold_per_budget[b]
                closest_steps = float(st_tensor.to(torch.float64).mean().item())
                if diff_cpu is not None:
                    cap = min(n_items, max_spearman_items)
                    rho = _spearman_corr_list(
                        st_tensor[:cap].to(torch.float64).tolist(),
                        diff_cpu[:cap].tolist(),
                    )

            at_budget[key] = {
                "metric_at_steps": None if interp_m is None else round(interp_m, 6),
                "secondary_at_steps": None if interp_sec is None else round(interp_sec, 6),
                "core_passes_at_steps": None if interp_passes is None else round(interp_passes, 6),
                "metric_at_core_passes": None if interp_flop_m is None else round(interp_flop_m, 6),
                "metric_at_core_passes_m2": None if interp_flop_m2 is None else round(interp_flop_m2, 6),
                "difficulty_spearman": None if rho is None else round(rho, 6),
                "closest_threshold": closest_tau,
                "closest_mean_steps": None if closest_steps is None else round(closest_steps, 6),
            }

        auc_steps = compute_frontier_auc(curve, auc_range[0], auc_range[1], x_key="mean_steps", y_key="metric")
        auc_passes = compute_frontier_auc(curve, auc_range[0], auc_range[1], x_key="mean_core_passes", y_key="metric")
        auc_passes_m2 = compute_frontier_auc(
            curve_m2, auc_range[0], auc_range[1], x_key="mean_core_passes", y_key="metric"
        )

        # Downsample stored curves to ~48 evenly-spaced points for compact JSON
        def _downsample(pts: List[Dict[str, float]], sort_key: str) -> List[Dict[str, float]]:
            pts_sorted = sorted(pts, key=lambda p: p[sort_key])
            if len(pts_sorted) > 48:
                idxs = [round(i * (len(pts_sorted) - 1) / 47) for i in range(48)]
                return [pts_sorted[i] for i in sorted(set(idxs))]
            return pts_sorted

        compact_curve = _downsample(curve, "mean_steps")
        compact_curve_m2 = compact_curve if curve_m2 is curve else _downsample(curve_m2, "mean_core_passes")

        return {
            "probe_cadence": probe_cadence,
            "auc_range": [auc_range[0], auc_range[1]],
            "auc_steps": None if auc_steps is None else round(auc_steps, 6),
            "auc_core_passes": None if auc_passes is None else round(auc_passes, 6),
            "auc_core_passes_m2": None if auc_passes_m2 is None else round(auc_passes_m2, 6),
            "at_budget": at_budget,
            "curve": compact_curve,
            "curve_m2": compact_curve_m2,
        }

    def evaluate_fixed_step_curve(
        step_values: Tensor,
        target_budgets: Sequence[float] = (),
        auc_range: Tuple[float, float] = (2.0, 6.0),
        secondary_step_values: Optional[Tensor] = None,
    ) -> Dict[str, object]:
        """Exact static uniform-depth baseline (randomized linear interpolation between integer steps)."""
        vals_cpu = step_values.detach().to("cpu", dtype=torch.float64)
        sec_cpu = secondary_step_values.detach().to("cpu", dtype=torch.float64) if secondary_step_values is not None else None
        t_max = vals_cpu.shape[1]
        curve: List[Dict[str, float]] = []
        for t in range(t_max):
            pt: Dict[str, float] = {
                "threshold": float(t + 1),
                "mean_steps": float(t + 1),
                "mean_core_passes": float(t + 1),
                "mean_core_passes_m2": float(t + 1),
                "metric": round(float(vals_cpu[:, t].mean().item()), 6),
            }
            if sec_cpu is not None:
                pt["secondary_metric"] = round(float(sec_cpu[:, t].mean().item()), 6)
            curve.append(pt)

        at_budget: Dict[str, Dict[str, Optional[float]]] = {}
        for b in target_budgets:
            key = f"{b:.1f}"
            interp_m = interpolate_frontier(curve, b, x_key="mean_steps", y_key="metric")
            interp_sec = (
                interpolate_frontier(curve, b, x_key="mean_steps", y_key="secondary_metric")
                if sec_cpu is not None
                else None
            )
            at_budget[key] = {
                "metric_at_steps": None if interp_m is None else round(interp_m, 6),
                "secondary_at_steps": None if interp_sec is None else round(interp_sec, 6),
                "core_passes_at_steps": round(b, 6),
                "metric_at_core_passes": None if interp_m is None else round(interp_m, 6),
                "metric_at_core_passes_m2": None if interp_m is None else round(interp_m, 6),
                "difficulty_spearman": 0.0,
                "closest_threshold": round(b, 6),
                "closest_mean_steps": round(b, 6),
            }

        auc_steps = compute_frontier_auc(curve, auc_range[0], auc_range[1], x_key="mean_steps", y_key="metric")
        return {
            "probe_cadence": 0,
            "auc_range": [auc_range[0], auc_range[1]],
            "auc_steps": None if auc_steps is None else round(auc_steps, 6),
            "auc_core_passes": None if auc_steps is None else round(auc_steps, 6),
            "auc_core_passes_m2": None if auc_steps is None else round(auc_steps, 6),
            "at_budget": at_budget,
            "curve": curve,
        }

    # -----------------------------------------------------------------------
    # Tier 2 Maze: Anytime Uniform Backbone & Zero-Shot Trace Collection
    # -----------------------------------------------------------------------

    def train_anytime_maze_backbone(
        seed: int,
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
        device: Optional[torch.device] = None,
    ) -> Tuple[JGARGridMazeModel, Dict[str, object]]:
        """Train a gate-free anytime recurrent Maze backbone via uniform all-step CE."""
        torch.manual_seed(seed)
        dev = device or torch.device("cpu")

        train_data = generate_maze_dataset(
            train_size, grid_size=grid_size, min_path_len=id_min_path, max_path_len=id_max_path, seed=seed
        )
        id_data = generate_maze_dataset(
            eval_size, grid_size=grid_size, min_path_len=id_min_path, max_path_len=id_max_path, seed=seed + 1000
        )
        ood_data = generate_maze_dataset(
            eval_size, grid_size=grid_size, min_path_len=ood_min_path, max_path_len=ood_max_path, seed=seed + 2000
        )

        cfg = JGARGridMazeConfig(
            grid_size=grid_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=2 * d_model,
            max_steps=max_steps,
            mode="fixed",  # zero halting controller used during forward
            kl_beta=0.0,
        )
        model = JGARGridMazeModel(cfg).to(dev)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        def _to_tensors(split: List[MazeExample]):
            grids = torch.tensor([ex["grid"] for ex in split], dtype=torch.long)
            masks = torch.tensor([ex["path_mask"] for ex in split], dtype=torch.long)
            depths = torch.tensor([ex["depth"] for ex in split], dtype=torch.float64)
            return grids, masks, depths

        tr_x, tr_y, _ = _to_tensors(train_data)
        id_x, id_y, id_depths = _to_tensors(id_data)
        ood_x, ood_y, ood_depths = _to_tensors(ood_data)

        t0 = time.perf_counter()
        model.train()
        n_train = tr_x.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n_train)
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                bx = tr_x[idx].to(dev)
                by = tr_y[idx].to(dev)
                optimizer.zero_grad(set_to_none=True)
                out = model(bx, max_steps=max_steps)
                # Uniform anytime supervision across all T steps (zero learned gate)
                bsz, t_steps, seq_len, _ = out.step_logits.shape
                targets = by.unsqueeze(1).expand(bsz, t_steps, seq_len)
                loss = F.cross_entropy(out.step_logits.reshape(-1, 2), targets.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "mps":
            torch.mps.synchronize()
        train_seconds = time.perf_counter() - t0

        meta: Dict[str, object] = {
            "params": sum(p.numel() for p in model.parameters()),
            "train_seconds": round(train_seconds, 2),
            "id_x": id_x,
            "id_y": id_y,
            "id_depths": id_depths,
            "ood_x": ood_x,
            "ood_y": ood_y,
            "ood_depths": ood_depths,
        }
        return model, meta

    @torch.no_grad()
    def collect_maze_step_traces(
        model: JGARGridMazeModel,
        x_all: Tensor,
        y_all: Tensor,
        eval_steps: int,
        batch_size: int = 64,
        fd_step_size: float = 5e-4,
        seed: int = 0,
    ) -> Dict[str, Tensor]:
        """Run one frozen eval pass collecting all candidate stopping scores & per-step accuracy."""
        model.eval()
        dev = next(model.parameters()).device
        eps = 1e-6

        exact_list: List[Tensor] = []
        cell_acc_list: List[Tensor] = []
        delta_list: List[Tensor] = []
        max_cell_delta_list: List[Tensor] = []
        entropy_list: List[Tensor] = []
        max_cell_entropy_list: List[Tensor] = []
        kappa_g_list: List[Tensor] = []
        rayleigh_g_list: List[Tensor] = []
        max_cell_kappa_g_list: List[Tensor] = []
        logit_kl_list: List[Tensor] = []

        for start in range(0, x_all.shape[0], batch_size):
            bx = x_all[start : start + batch_size].to(dev)
            by = y_all[start : start + batch_size].to(dev)
            bsz = bx.shape[0]

            pos = model.row_emb(model._row_idx) + model.col_emb(model._col_idx)
            u = model.prelude_norm(model.token_emb(bx) + pos.unsqueeze(0))
            h = u

            def residual_fn(state: Tensor) -> Tensor:
                return model.block.residual_update(state, u)

            b_exact, b_cell = [], []
            b_delta, b_mcd = [], []
            b_ent, b_mce = [], []
            b_kg, b_rq, b_mckg = [], [], []
            b_kl = []
            prev_log_p: Optional[Tensor] = None

            for t in range(eval_steps):
                delta_h = model.block.residual_update(h, u)
                h_next = h + delta_h

                delta = delta_h.flatten(1).norm(dim=1) / (h.flatten(1).norm(dim=1) + eps)
                cell_delta = delta_h.norm(dim=-1) / (h.norm(dim=-1) + eps)  # (B, L)
                max_cell_delta = cell_delta.max(dim=-1).values

                # Zero-cancellation direct-G FD: sequence-level (kappa_G, rho_G) & per-cell max_cell_kappa_G
                kg, rq = residual_jacobian_direct_fd(
                    residual_fn, h, delta_h, step_size=fd_step_size, per_token=False, eps=eps
                )
                cell_kg, _ = residual_jacobian_direct_fd(
                    residual_fn, h, delta_h, step_size=fd_step_size, per_token=True, eps=eps
                )
                max_cell_kg = cell_kg.max(dim=-1).values

                normed = model.coda_norm(h_next)
                logits_t = model.coda_head(normed)  # (B, L, 2)
                log_p = F.log_softmax(logits_t, dim=-1)
                p = log_p.exp()
                cell_ent = -(p * log_p).sum(dim=-1)  # (B, L)
                mean_ent = cell_ent.mean(dim=-1)
                max_ent = cell_ent.max(dim=-1).values

                if prev_log_p is None:
                    kl_step = torch.full((bsz,), float("inf"), device=dev)
                else:
                    # Mean per-cell KL(p^(t) || p^(t-1))
                    kl_step = (p * (log_p - prev_log_p)).sum(dim=-1).mean(dim=-1).clamp_min(0.0)
                prev_log_p = log_p

                preds = logits_t.argmax(dim=-1)  # (B, L)
                cell_eq = (preds == by)
                b_exact.append(cell_eq.all(dim=-1).to(torch.float32).cpu())
                b_cell.append(cell_eq.to(torch.float32).mean(dim=-1).cpu())
                b_delta.append(delta.cpu())
                b_mcd.append(max_cell_delta.cpu())
                b_ent.append(mean_ent.cpu())
                b_mce.append(max_ent.cpu())
                b_kg.append(kg.cpu())
                b_rq.append(rq.cpu())
                b_mckg.append(max_cell_kg.cpu())
                b_kl.append(kl_step.cpu())

                h = h_next

            exact_list.append(torch.stack(b_exact, dim=1))
            cell_acc_list.append(torch.stack(b_cell, dim=1))
            delta_list.append(torch.stack(b_delta, dim=1))
            max_cell_delta_list.append(torch.stack(b_mcd, dim=1))
            entropy_list.append(torch.stack(b_ent, dim=1))
            max_cell_entropy_list.append(torch.stack(b_mce, dim=1))
            kappa_g_list.append(torch.stack(b_kg, dim=1))
            rayleigh_g_list.append(torch.stack(b_rq, dim=1))
            max_cell_kappa_g_list.append(torch.stack(b_mckg, dim=1))
            logit_kl_list.append(torch.stack(b_kl, dim=1))

        kappa_g = torch.cat(kappa_g_list, dim=0)
        rayleigh_g = torch.cat(rayleigh_g_list, dim=0)
        exact = torch.cat(exact_list, dim=0)
        # Proposition 2 hard contractive gate (refuse to halt when rho_G > 0) and smooth expansion penalty
        kappa_g_contractive = torch.where(rayleigh_g <= 0.0, kappa_g, torch.full_like(kappa_g, float("inf")))
        kappa_g_smooth_rho = kappa_g + torch.clamp(rayleigh_g, min=0.0)
        kappa_g_rel = kappa_g / (kappa_g[:, :1] + eps)
        # Non-causal oracle ceiling: stop at the earliest step where maze is solved (0 if solved, +inf else)
        oracle = torch.where(exact >= 0.5, torch.zeros_like(exact), torch.full_like(exact, float("inf")))

        gen = torch.Generator().manual_seed(10_000 + seed)
        random_exit = torch.rand(kappa_g.shape, generator=gen)

        return {
            "exact": exact,
            "cell_acc": torch.cat(cell_acc_list, dim=0),
            "delta": torch.cat(delta_list, dim=0),
            "max_cell_delta": torch.cat(max_cell_delta_list, dim=0),
            "entropy": torch.cat(entropy_list, dim=0),
            "max_cell_entropy": torch.cat(max_cell_entropy_list, dim=0),
            "logit_kl": torch.cat(logit_kl_list, dim=0),
            "kappa_g": kappa_g,
            "rayleigh_g": rayleigh_g,
            "kappa_g_contractive": kappa_g_contractive,
            "kappa_g_smooth_rho": kappa_g_smooth_rho,
            "max_cell_kappa_g": torch.cat(max_cell_kappa_g_list, dim=0),
            "kappa_g_rel": kappa_g_rel,
            "random_exit": random_exit,
            "oracle": oracle,
        }

    # -----------------------------------------------------------------------
    # Tier 3 Causal LM: Anytime Uniform Backbone, Traces & True State Freeze
    # -----------------------------------------------------------------------

    def train_anytime_lm_backbone(
        seed: int,
        train_stream: Tensor,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 1024,
        seq_len: int = 128,
        n_prelude_layers: int = 1,
        n_recurrent_layers: int = 2,
        max_steps: int = 6,
        train_steps: int = 400,
        batch_size: int = 16,
        lr: float = 6e-4,
        device: Optional[torch.device] = None,
    ) -> Tuple[JGARLanguageModel, Dict[str, object]]:
        """Train a gate-free anytime causal LM backbone via uniform all-step next-token CE."""
        torch.manual_seed(seed)
        dev = device or torch.device("cpu")

        cfg = JGARLMConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            max_seq_len=seq_len,
            n_prelude_layers=n_prelude_layers,
            n_recurrent_layers=n_recurrent_layers,
            max_steps=max_steps,
            mode="fixed",
            kl_beta=0.0,
        )
        model = JGARLanguageModel(cfg).to(dev)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, train_steps))

        max_start = train_stream.shape[0] - seq_len - 1
        offsets = torch.arange(seq_len)

        t0 = time.perf_counter()
        model.train()
        for _ in range(train_steps):
            starts = torch.randint(0, max_start, (batch_size,))
            idx = starts.unsqueeze(1) + offsets.unsqueeze(0)
            bx = train_stream[idx].to(dev)
            by = train_stream[idx + 1].to(dev)

            optimizer.zero_grad(set_to_none=True)
            out = model(bx, max_steps=max_steps)
            # Uniform anytime CE across all T steps (zero learned gate)
            flat_y = by.reshape(-1)
            loss_sum = torch.zeros((), device=dev)
            for t in range(max_steps):
                loss_sum = loss_sum + F.cross_entropy(out.step_logits[:, t].reshape(-1, vocab_size), flat_y)
            loss = loss_sum / float(max_steps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "mps":
            torch.mps.synchronize()
        train_seconds = time.perf_counter() - t0
        tok_per_sec = (train_steps * batch_size * seq_len) / max(1e-6, train_seconds)

        meta: Dict[str, object] = {
            "params": sum(p.numel() for p in model.parameters()),
            "train_seconds": round(train_seconds, 2),
            "train_tok_per_sec": round(tok_per_sec, 1),
        }
        return model, meta

    @torch.no_grad()
    def collect_lm_step_traces(
        model: JGARLanguageModel,
        val_stream: Tensor,
        eval_batches: int = 24,
        batch_size: int = 16,
        seq_len: int = 128,
        fd_step_size: float = 5e-4,
        seed: int = 0,
    ) -> Dict[str, Tensor]:
        """Run one frozen validation pass collecting per-token stopping scores & per-step NLL."""
        model.eval()
        dev = next(model.parameters()).device
        t_max = model.cfg.max_steps
        vocab_size = model.cfg.vocab_size
        eps = 1e-6

        n_chunks = max(1, min(eval_batches, (val_stream.shape[0] - 1) // (batch_size * seq_len)))

        nll_list: List[Tensor] = []
        delta_list: List[Tensor] = []
        entropy_list: List[Tensor] = []
        logit_kl_list: List[Tensor] = []
        kappa_g_list: List[Tensor] = []
        rayleigh_g_list: List[Tensor] = []

        for b_idx in range(n_chunks):
            offset = b_idx * batch_size * seq_len
            chunk = val_stream[offset : offset + batch_size * seq_len + 1]
            if chunk.shape[0] < batch_size * seq_len + 1:
                break
            bx = chunk[:-1].view(batch_size, seq_len).to(dev)
            by = chunk[1:].view(batch_size, seq_len).to(dev)

            positions = torch.arange(seq_len, device=dev).unsqueeze(0)
            u = model.token_emb(bx) + model.pos_emb(positions)
            for layer in model.prelude:
                u = layer(u)
            u = model.prelude_norm(u)
            h = u

            def residual_fn(state: Tensor) -> Tensor:
                return model.core.residual_update(state, u)

            b_nll, b_delta, b_ent, b_kl, b_kg, b_rq = [], [], [], [], [], []
            prev_log_p: Optional[Tensor] = None
            flat_y = by.reshape(-1)

            for t in range(t_max):
                delta_h = model.core.residual_update(h, u)
                h_next = h + delta_h
                delta = delta_h.norm(dim=-1) / (h.norm(dim=-1) + eps)  # (B, L)

                kg, rq = residual_jacobian_direct_fd(
                    residual_fn, h, delta_h, step_size=fd_step_size, per_token=True, eps=eps
                )

                normed = model.coda_norm(h_next)
                logits_t = model.lm_head(normed)  # (B, L, V)
                log_p = F.log_softmax(logits_t, dim=-1)
                p = log_p.exp()
                ent = -(p * log_p).sum(dim=-1)  # (B, L)

                nll_t = F.cross_entropy(logits_t.reshape(-1, vocab_size), flat_y, reduction="none").view(
                    batch_size, seq_len
                )

                if prev_log_p is None:
                    kl_t = torch.full((batch_size, seq_len), float("inf"), device=dev)
                else:
                    kl_t = (p * (log_p - prev_log_p)).sum(dim=-1).clamp_min(0.0)
                prev_log_p = log_p

                b_nll.append(nll_t.reshape(-1).cpu())
                b_delta.append(delta.reshape(-1).cpu())
                b_ent.append(ent.reshape(-1).cpu())
                b_kl.append(kl_t.reshape(-1).cpu())
                b_kg.append(kg.reshape(-1).cpu())
                b_rq.append(rq.reshape(-1).cpu())

                h = h_next

            nll_list.append(torch.stack(b_nll, dim=1))
            delta_list.append(torch.stack(b_delta, dim=1))
            entropy_list.append(torch.stack(b_ent, dim=1))
            logit_kl_list.append(torch.stack(b_kl, dim=1))
            kappa_g_list.append(torch.stack(b_kg, dim=1))
            rayleigh_g_list.append(torch.stack(b_rq, dim=1))

        nll = torch.cat(nll_list, dim=0)  # (N_tok, T)
        kappa_g = torch.cat(kappa_g_list, dim=0)
        rayleigh_g = torch.cat(rayleigh_g_list, dim=0)
        kappa_g_rel = kappa_g / (kappa_g[:, :1] + eps)
        abs_rayleigh_g = rayleigh_g.abs()
        # Non-causal oracle ceiling: excess NLL over token's own minimum-NLL step across 1..T
        oracle = (nll - nll.min(dim=1, keepdim=True).values).clamp_min(0.0)

        gen = torch.Generator().manual_seed(20_000 + seed)
        random_exit = torch.rand(kappa_g.shape, generator=gen)

        return {
            "nll": nll,
            "final_surprisal": nll[:, -1].clone(),
            "delta": torch.cat(delta_list, dim=0),
            "entropy": torch.cat(entropy_list, dim=0),
            "logit_kl": torch.cat(logit_kl_list, dim=0),
            "kappa_g": kappa_g,
            "rayleigh_g": rayleigh_g,
            "kappa_g_rel": kappa_g_rel,
            "abs_rayleigh_g": abs_rayleigh_g,
            "random_exit": random_exit,
            "oracle": oracle,
        }

    @torch.no_grad()
    def evaluate_lm_causal_state_freeze(
        model: JGARLanguageModel,
        val_stream: Tensor,
        rule: str,
        threshold: float,
        eval_batches: int = 24,
        batch_size: int = 16,
        seq_len: int = 128,
        fd_step_size: float = 5e-4,
    ) -> Dict[str, float]:
        """Verify true causal state-freezing per-token early exit at a fixed threshold.

        When token i halts at step t_i (score <= threshold), its hidden state h_i
        is frozen in place (h_i^(t) = h_i^(t_i) for all t > t_i), so later tokens
        j > i literally attend to the frozen state of early-exited prefix tokens.
        """
        model.eval()
        dev = next(model.parameters()).device
        t_max = model.cfg.max_steps
        vocab_size = model.cfg.vocab_size
        eps = 1e-6

        n_chunks = max(1, min(eval_batches, (val_stream.shape[0] - 1) // (batch_size * seq_len)))
        total_nll = 0.0
        total_steps = 0.0
        total_tokens = 0

        for b_idx in range(n_chunks):
            offset = b_idx * batch_size * seq_len
            chunk = val_stream[offset : offset + batch_size * seq_len + 1]
            if chunk.shape[0] < batch_size * seq_len + 1:
                break
            bx = chunk[:-1].view(batch_size, seq_len).to(dev)
            by = chunk[1:].view(batch_size, seq_len).to(dev)

            positions = torch.arange(seq_len, device=dev).unsqueeze(0)
            u = model.token_emb(bx) + model.pos_emb(positions)
            for layer in model.prelude:
                u = layer(u)
            u = model.prelude_norm(u)
            h = u

            def residual_fn(state: Tensor) -> Tensor:
                return model.core.residual_update(state, u)

            halted = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=dev)
            stop_step = torch.full((batch_size, seq_len), t_max, dtype=torch.int64, device=dev)
            final_logits = torch.zeros(batch_size, seq_len, vocab_size, device=dev)
            kappa_step1: Optional[Tensor] = None
            prev_log_p: Optional[Tensor] = None

            for t in range(t_max):
                delta_h = model.core.residual_update(h, u)
                h_cand = h + delta_h
                # Freeze hidden states of already-halted tokens BEFORE computing probes/readout for active tokens
                h_next = torch.where(halted.unsqueeze(-1), h, h_cand)

                # Compute rule score on current step
                if rule == "delta":
                    score = delta_h.norm(dim=-1) / (h.norm(dim=-1) + eps)
                elif rule in ("kappa_g", "kappa_g_rel", "abs_rayleigh_g"):
                    kg, rq = residual_jacobian_direct_fd(
                        residual_fn, h, delta_h, step_size=fd_step_size, per_token=True, eps=eps
                    )
                    if kappa_step1 is None:
                        kappa_step1 = kg
                    if rule == "kappa_g":
                        score = kg
                    elif rule == "kappa_g_rel":
                        score = kg / (kappa_step1 + eps)
                    else:
                        score = rq.abs()
                elif rule in ("entropy", "logit_kl"):
                    normed_tmp = model.coda_norm(h_next)
                    logits_tmp = model.lm_head(normed_tmp)
                    log_p = F.log_softmax(logits_tmp, dim=-1)
                    p = log_p.exp()
                    if rule == "entropy":
                        score = -(p * log_p).sum(dim=-1)
                    else:
                        if prev_log_p is None:
                            score = torch.full((batch_size, seq_len), float("inf"), device=dev)
                        else:
                            score = (p * (log_p - prev_log_p)).sum(dim=-1).clamp_min(0.0)
                        prev_log_p = log_p
                else:
                    raise ValueError(f"Unsupported state-freeze rule: {rule}")

                newly_halted = (~halted) & ((score <= threshold) | (t == t_max - 1))
                if newly_halted.any():
                    normed = model.coda_norm(h_next)
                    logits_t = model.lm_head(normed)
                    final_logits = torch.where(newly_halted.unsqueeze(-1), logits_t, final_logits)
                    stop_step = torch.where(newly_halted, torch.full_like(stop_step, t + 1), stop_step)
                    halted = halted | newly_halted

                h = h_next
                if halted.all():
                    break

            nll = F.cross_entropy(final_logits.reshape(-1, vocab_size), by.reshape(-1), reduction="sum")
            total_nll += float(nll.item())
            total_steps += float(stop_step.sum().item())
            total_tokens += int(by.numel())

        mean_nll = total_nll / max(1, total_tokens)
        return {
            "mean_steps": round(total_steps / max(1, total_tokens), 6),
            "nll": round(mean_nll, 6),
            "perplexity": round(math.exp(min(20.0, mean_nll)), 4),
        }

except ImportError:
    pass
