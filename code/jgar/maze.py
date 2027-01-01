"""Tier 2 Benchmark: 2D Grid Maze Shortest-Path Solver with exact BFS depth d*(x).

Generates solvable H x W mazes stratified by exact shortest-path length from
Start (S) to Goal (G), plus a weight-tied Recurrent Transformer (`JGARGridMazeModel`)
that predicts the shortest-path cell mask while exposing per-cell JVP sensitivity
maps kappa_i^(t) across recurrent refinement steps.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple, TypedDict

WALL = 0
OPEN = 1
START = 2
GOAL = 3


class MazeExample(TypedDict):
    grid: List[int]        # Flattened H*W tokens in {0=WALL, 1=OPEN, 2=START, 3=GOAL}
    path_mask: List[int]   # Flattened H*W binary mask (1 on shortest path incl. S & G)
    depth: int             # Exact BFS shortest-path length d*(x)
    height: int
    width: int


def _bfs_shortest_path(
    grid: List[List[int]],
    start: Tuple[int, int],
    goal: Tuple[int, int],
) -> Optional[List[Tuple[int, int]]]:
    """Return shortest 4-neighbor path from start to goal, or None if unreachable."""
    h, w = len(grid), len(grid[0])
    q = deque([start])
    parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}

    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            path: List[Tuple[int, int]] = []
            cur: Optional[Tuple[int, int]] = goal
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return path
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and grid[nr][nc] != WALL and (nr, nc) not in parent:
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))
    return None


def _carve_spanning_maze(height: int, width: int, rng: random.Random, braid_prob: float = 0.08) -> List[List[int]]:
    """Carve a solvable maze on an odd-dimension grid with optional small loops."""
    grid = [[WALL for _ in range(width)] for _ in range(height)]
    # Start DFS carving from odd coordinates (1, 1) if interior exists, else (0, 0)
    r0 = 1 if height >= 3 else 0
    c0 = 1 if width >= 3 else 0
    grid[r0][c0] = OPEN
    stack = [(r0, c0)]

    while stack:
        r, c = stack[-1]
        dirs = [(-2, 0), (2, 0), (0, -2), (0, 2)]
        rng.shuffle(dirs)
        carved = False
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width and grid[nr][nc] == WALL:
                grid[r + dr // 2][c + dc // 2] = OPEN
                grid[nr][nc] = OPEN
                stack.append((nr, nc))
                carved = True
                break
        if not carved:
            stack.pop()

    # Optional light braiding (a few extra corridors create alternate routes / dead ends)
    if braid_prob > 0.0 and height >= 5 and width >= 5:
        for r in range(1, height - 1):
            for c in range(1, width - 1):
                if grid[r][c] == WALL and rng.random() < braid_prob:
                    open_n = sum(
                        1
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if grid[r + dr][c + dc] == OPEN
                    )
                    if open_n == 2:
                        grid[r][c] = OPEN
    return grid


def generate_maze_dataset(
    num_samples: int,
    grid_size: int = 9,
    min_path_len: int = 2,
    max_path_len: int = 12,
    braid_prob: float = 0.05,
    seed: int = 42,
) -> List[MazeExample]:
    """Generate solvable grid_size x grid_size mazes filtered to [min_path_len, max_path_len].

    Each example stores:
      - `grid`: flattened grid tokens in {WALL, OPEN, START, GOAL}
      - `path_mask`: flattened binary mask of the unique/shortest BFS path
      - `depth`: exact shortest-path step count `len(path) - 1`
    """
    if grid_size < 5 or grid_size % 2 == 0:
        raise ValueError("grid_size must be an odd integer >= 5 (e.g., 7, 9, 11)")
    if min_path_len < 1 or min_path_len > max_path_len:
        raise ValueError("Require 1 <= min_path_len <= max_path_len")

    rng = random.Random(seed)
    examples: List[MazeExample] = []
    attempts = 0
    max_attempts = num_samples * 80

    while len(examples) < num_samples and attempts < max_attempts:
        attempts += 1
        grid = _carve_spanning_maze(grid_size, grid_size, rng, braid_prob=braid_prob)
        open_cells = [
            (r, c)
            for r in range(grid_size)
            for c in range(grid_size)
            if grid[r][c] == OPEN
        ]
        if len(open_cells) < 2:
            continue

        # Sample a start cell and compute BFS distances to all reachable open cells
        start = rng.choice(open_cells)
        q = deque([start])
        dist: Dict[Tuple[int, int], int] = {start: 0}
        while q:
            r, c = q.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size and grid[nr][nc] == OPEN and (nr, nc) not in dist:
                    dist[(nr, nc)] = dist[(r, c)] + 1
                    q.append((nr, nc))

        # Pick a target distance uniformly among valid distances present in this maze
        valid_dists = sorted({d for d in dist.values() if min_path_len <= d <= max_path_len})
        if not valid_dists:
            continue
        target_d = rng.choice(valid_dists)
        candidates = [cell for cell, d in dist.items() if d == target_d]
        goal = rng.choice(candidates)

        path = _bfs_shortest_path(grid, start, goal)
        if path is None or len(path) - 1 != target_d:
            continue

        flat_grid = [grid[r][c] for r in range(grid_size) for c in range(grid_size)]
        flat_grid[start[0] * grid_size + start[1]] = START
        flat_grid[goal[0] * grid_size + goal[1]] = GOAL

        path_set = set(path)
        flat_mask = [1 if (r, c) in path_set else 0 for r in range(grid_size) for c in range(grid_size)]

        examples.append(
            MazeExample(
                grid=flat_grid,
                path_mask=flat_mask,
                depth=target_d,
                height=grid_size,
                width=grid_size,
            )
        )

    if len(examples) < num_samples:
        raise RuntimeError(
            f"Generated only {len(examples)}/{num_samples} mazes with path length in [{min_path_len}, {max_path_len}] "
            f"for grid_size={grid_size}. Try widening the path range or increasing grid_size."
        )
    return examples


# ---------------------------------------------------------------------------
# PyTorch Tier 2 Model (imported lazily so pure-Python maze generation works
# without PyTorch installed)
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch import Tensor

    from .model import (
        ControllerMode,
        ControllerType,
        HaltingController,
        RecurrentTransformerBlock,
        check_controller,
    )
    from .probes import (
        directional_contraction_jvp,
        finite_difference_jvp,
        hutchinson_frobenius_jvp,
        replay_rng,
        residual_jacobian_direct_fd,
        residual_jacobian_fd,
        residual_jacobian_jvp,
        rng_state,
    )

    @dataclass
    class JGARGridMazeConfig:
        grid_size: int = 9
        d_model: int = 128
        n_heads: int = 4
        d_ff: int = 256
        max_steps: int = 12
        mode: ControllerMode = "jgar_dir"
        controller_type: ControllerType = "concat"
        probe_cadence: int = 1
        hutchinson_probes: int = 1
        detach_diagnostics: bool = True
        prior_lambda: float = 0.2
        kl_beta: float = 0.02
        fd_step_size: float = 1e-3
        dropout: float = 0.0

    @dataclass
    class JGARGridMazeOutput:
        step_logits: Tensor  # (B, T, L, 2) per-cell binary logits
        halting_probs: Tensor  # (B, T)
        expected_steps: Tensor  # (B,)
        final_logits: Tensor  # (B, L, 2)
        diagnostics: Dict[str, List[Tensor]] = field(default_factory=dict)
        per_cell_kappa: List[Tensor] = field(default_factory=list)  # list of (B, L)

    class JGARGridMazeModel(nn.Module):
        """Weight-tied Recurrent Transformer for 2D grid maze shortest-path prediction.

        Uses 2D learned row + column positional embeddings, persistent input anchor u,
        and per-cell binary readout while logging both global and per-cell JVP
        sensitivity maps across recurrent steps.
        """

        DIAG_DIM = 5

        def __init__(self, cfg: JGARGridMazeConfig):
            super().__init__()
            check_controller(cfg.mode, cfg.controller_type)
            self.cfg = cfg
            self.token_emb = nn.Embedding(4, cfg.d_model)
            self.row_emb = nn.Embedding(cfg.grid_size, cfg.d_model)
            self.col_emb = nn.Embedding(cfg.grid_size, cfg.d_model)
            self.prelude_norm = nn.LayerNorm(cfg.d_model)

            self.block = RecurrentTransformerBlock(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                d_ff=cfg.d_ff,
                dropout=cfg.dropout,
            )

            diag_dim = 0 if cfg.mode in ("pondernet", "fixed") else self.DIAG_DIM
            ctrl_type: ControllerType = "concat" if cfg.mode in ("pondernet", "fixed") else cfg.controller_type
            self.controller = HaltingController(cfg.d_model, diag_dim, controller_type=ctrl_type)
            self.coda_norm = nn.LayerNorm(cfg.d_model)
            self.coda_head = nn.Linear(cfg.d_model, 2)

            # Precompute 2D coordinate indices
            coords = torch.arange(cfg.grid_size)
            rows = coords.repeat_interleave(cfg.grid_size)
            cols = coords.repeat(cfg.grid_size)
            self.register_buffer("_row_idx", rows, persistent=False)
            self.register_buffer("_col_idx", cols, persistent=False)

        def forward(
            self,
            grids: Tensor,
            max_steps: Optional[int] = None,
            record_per_cell_sensitivity: bool = False,
        ) -> JGARGridMazeOutput:
            bsz, seq_len = grids.shape
            device = grids.device
            t_max = max_steps or self.cfg.max_steps
            eps = 1e-6

            pos = self.row_emb(self._row_idx) + self.col_emb(self._col_idx)
            u = self.prelude_norm(self.token_emb(grids) + pos.unsqueeze(0))
            h = u

            c_rem = torch.ones(bsz, device=device)
            prev_log_delta = torch.zeros(bsz, device=device)
            cached_kappa = torch.ones(bsz, device=device)
            cached_nu = torch.ones(bsz, device=device)
            cached_rayleigh = torch.zeros(bsz, device=device)

            step_logits_list: List[Tensor] = []
            halt_probs_list: List[Tensor] = []
            per_cell_kappa_list: List[Tensor] = []
            diag_trace: Dict[str, List[Tensor]] = {"delta": [], "kappa": [], "nu_f": [], "rayleigh": [], "lambda": []}

            # Probes must see the dropout masks of the step they differentiate
            has_dropout = self.training and self.cfg.dropout > 0.0
            step_rng: Optional[Tensor] = None

            def step_fn(state: Tensor) -> Tensor:
                with replay_rng(step_rng, device):
                    return self.block(state, u)

            def residual_fn(state: Tensor) -> Tensor:
                with replay_rng(step_rng, device):
                    return self.block.residual_update(state, u)

            for t in range(t_max):
                if has_dropout:
                    step_rng = rng_state(device)
                if self.cfg.mode == "jgar_v2_fd":
                    delta_h = self.block.residual_update(h, u)
                    h_next = h + delta_h
                else:
                    h_next = self.block(h, u)
                    delta_h = h_next - h
                delta = delta_h.flatten(1).norm(dim=1) / (h.flatten(1).norm(dim=1) + eps)

                should_probe = (t % max(1, self.cfg.probe_cadence)) == 0
                if should_probe:
                    if self.cfg.mode == "jgar_v2_dir":
                        if record_per_cell_sensitivity:
                            cell_kg, cell_rq = residual_jacobian_jvp(
                                step_fn, h, delta_h, detach_inputs=self.cfg.detach_diagnostics, per_token=True, eps=eps
                            )
                            per_cell_kappa_list.append(cell_kg.detach())
                            cached_kappa = (cell_kg.pow(2).mean(dim=-1) + eps).sqrt()
                            cached_rayleigh = cell_rq.mean(dim=-1)
                        else:
                            cached_kappa, cached_rayleigh = residual_jacobian_jvp(
                                step_fn, h, delta_h, detach_inputs=self.cfg.detach_diagnostics, per_token=False, eps=eps
                            )
                    elif self.cfg.mode == "jgar_v2_fd":
                        if record_per_cell_sensitivity:
                            cell_kg, cell_rq = residual_jacobian_direct_fd(
                                residual_fn, h, delta_h, step_size=0.5 * self.cfg.fd_step_size, per_token=True, eps=eps
                            )
                            per_cell_kappa_list.append(cell_kg.detach())
                            cached_kappa = (cell_kg.pow(2).mean(dim=-1) + eps).sqrt()
                            cached_rayleigh = cell_rq.mean(dim=-1)
                        else:
                            cached_kappa, cached_rayleigh = residual_jacobian_direct_fd(
                                residual_fn, h, delta_h, step_size=0.5 * self.cfg.fd_step_size, per_token=False, eps=eps
                            )
                    elif self.cfg.mode in ("jgar_dir", "jgar_full"):
                        if record_per_cell_sensitivity:
                            cell_k = directional_contraction_jvp(
                                step_fn,
                                h,
                                delta_h,
                                detach_inputs=self.cfg.detach_diagnostics,
                                per_token=True,
                                eps=eps,
                            )
                            per_cell_kappa_list.append(cell_k.detach())
                            cached_kappa = (cell_k.pow(2).mean(dim=-1) + eps).sqrt()
                        else:
                            cached_kappa = directional_contraction_jvp(
                                step_fn,
                                h,
                                delta_h,
                                detach_inputs=self.cfg.detach_diagnostics,
                                per_token=False,
                                eps=eps,
                            )
                    elif self.cfg.mode == "jgar_fd":
                        if record_per_cell_sensitivity:
                            with torch.no_grad():
                                norms = delta_h.detach().flatten(1).norm(dim=1).clamp_min(eps)
                                u_hat = delta_h.detach() / norms.view(-1, 1, 1)
                                approx = (step_fn(h.detach() + self.cfg.fd_step_size * u_hat) - h_next.detach()) / self.cfg.fd_step_size
                                cell_k = approx.norm(dim=-1) * math.sqrt(seq_len)
                                per_cell_kappa_list.append(cell_k.detach())
                                cached_kappa = approx.flatten(1).norm(dim=1)
                        else:
                            cached_kappa = finite_difference_jvp(
                                step_fn, h, h_next, delta_h, step_size=self.cfg.fd_step_size, eps=eps
                            )
                    elif self.cfg.mode == "random_probe":
                        cached_kappa = torch.exp(torch.randn(bsz, device=device) * 0.25)
                        cached_rayleigh = torch.randn(bsz, device=device) * 0.25

                    if self.cfg.mode in ("jgar_hutch", "jgar_full"):
                        cached_nu = hutchinson_frobenius_jvp(
                            step_fn,
                            h,
                            num_probes=self.cfg.hutchinson_probes,
                            detach_inputs=self.cfg.detach_diagnostics,
                            eps=eps,
                        )
                    elif self.cfg.mode == "random_probe":
                        cached_nu = torch.exp(torch.randn(bsz, device=device) * 0.25)

                log_delta = torch.log(delta + eps)
                accel = log_delta - prev_log_delta if t > 0 else torch.zeros_like(log_delta)
                prev_log_delta = log_delta.detach()

                kappa_feat = (
                    torch.log(cached_kappa + eps)
                    if self.cfg.mode in ("jgar_dir", "jgar_full", "jgar_fd", "jgar_v2_dir", "jgar_v2_fd", "random_probe")
                    else torch.zeros_like(log_delta)
                )
                if self.cfg.mode in ("jgar_v2_dir", "jgar_v2_fd"):
                    third_feat = torch.tanh(cached_rayleigh)
                elif self.cfg.mode in ("jgar_hutch", "jgar_full", "random_probe"):
                    third_feat = torch.log(cached_nu + eps)
                else:
                    third_feat = torch.zeros_like(log_delta)
                step_frac = torch.full_like(log_delta, float(t + 1) / float(t_max))
                s_vec = torch.stack([log_delta, kappa_feat, third_feat, accel, step_frac], dim=-1)
                if self.cfg.detach_diagnostics:
                    s_vec = s_vec.detach()

                normed = self.coda_norm(h_next)
                logits_t = self.coda_head(normed)  # (B, L, 2)
                step_logits_list.append(logits_t)

                pooled = normed.mean(dim=1)
                if self.cfg.mode == "fixed":
                    lam = torch.ones(bsz, device=device) if t == t_max - 1 else torch.zeros(bsz, device=device)
                elif self.cfg.mode == "pondernet":
                    lam = self.controller(pooled, None)
                else:
                    lam = self.controller(pooled, s_vec)

                p_t = c_rem if t == t_max - 1 else c_rem * lam
                c_rem = c_rem * (1.0 - lam)
                halt_probs_list.append(p_t)

                diag_trace["delta"].append(delta.detach())
                diag_trace["kappa"].append(cached_kappa.detach())
                diag_trace["nu_f"].append(cached_nu.detach())
                diag_trace["rayleigh"].append(cached_rayleigh.detach())
                diag_trace["lambda"].append(lam.detach())
                h = h_next

            step_logits = torch.stack(step_logits_list, dim=1)  # (B, T, L, 2)
            halting_probs = torch.stack(halt_probs_list, dim=1)  # (B, T)
            steps_idx = torch.arange(1, halting_probs.shape[1] + 1, device=device, dtype=halting_probs.dtype)
            expected_steps = (halting_probs * steps_idx.unsqueeze(0)).sum(dim=1)
            final_logits = (step_logits * halting_probs.unsqueeze(-1).unsqueeze(-1)).sum(dim=1)

            return JGARGridMazeOutput(
                step_logits=step_logits,
                halting_probs=halting_probs,
                expected_steps=expected_steps,
                final_logits=final_logits,
                diagnostics=diag_trace,
                per_cell_kappa=per_cell_kappa_list,
            )

    def compute_maze_loss(
        output: JGARGridMazeOutput,
        path_masks: Tensor,
        cfg: JGARGridMazeConfig,
        kl_weight_override: Optional[float] = None,
    ) -> Dict[str, Tensor]:
        """Expected per-cell cross-entropy + KL prior (supports KL warmup override)."""
        bsz, t_steps, seq_len, _ = output.step_logits.shape
        device = output.step_logits.device
        targets = path_masks.unsqueeze(1).expand(bsz, t_steps, seq_len)

        per_cell_ce = F.cross_entropy(
            output.step_logits.reshape(-1, 2),
            targets.reshape(-1),
            reduction="none",
        ).view(bsz, t_steps, seq_len)
        per_step_ce = per_cell_ce.mean(dim=-1)  # (B, T)
        task_loss = (output.halting_probs * per_step_ce).sum(dim=1).mean()

        beta = cfg.kl_beta if kl_weight_override is None else kl_weight_override
        if cfg.mode == "fixed" or beta <= 0.0:
            kl_loss = torch.zeros((), device=device)
        else:
            steps = torch.arange(t_steps, device=device, dtype=output.halting_probs.dtype)
            prior = cfg.prior_lambda * ((1.0 - cfg.prior_lambda) ** steps)
            prior = prior / prior.sum()
            p_clamped = output.halting_probs.clamp_min(1e-8)
            kl_loss = (p_clamped * (p_clamped.log() - prior.clamp_min(1e-8).log().unsqueeze(0))).sum(dim=1).mean()

        return {
            "loss": task_loss + beta * kl_loss,
            "task_loss": task_loss,
            "kl_loss": kl_loss,
            "mean_steps": output.expected_steps.mean(),
        }

except ImportError:
    pass
