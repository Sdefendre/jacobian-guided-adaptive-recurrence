"""Minimal PyTorch reference implementation of JGAR and its ablation baselines.

Supports every model configuration in Table 2 & Table 3 of the JGAR working paper:
  - "jgar_dir"       : Deterministic 1-JVP directional contraction kappa^(t)
  - "jgar_hutch"     : K-probe Hutchinson Frobenius sensitivity nu_F^(t)
  - "jgar_full"      : Both kappa^(t) and nu_F^(t)
  - "jgar_fd"        : Finite-difference directional proxy (no forward-mode AD)
  - "residual_only"  : Critical ablation using delta^(t) without Jacobian probes
  - "random_probe"   : Critical control replacing JVP scalars with Gaussian noise
  - "pondernet"      : State-only PonderNet halting (Banino et al., 2021)
  - "fixed"          : Weight-tied fixed-T recurrent Transformer
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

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

ControllerMode = Literal[
    "jgar_dir",
    "jgar_hutch",
    "jgar_full",
    "jgar_fd",
    "jgar_v2_dir",
    "jgar_v2_fd",
    "residual_only",
    "random_probe",
    "pondernet",
    "fixed",
]

ControllerType = Literal["concat", "diag_only", "gated"]
TaskLossType = Literal["halt", "uniform", "mix"]


def check_controller(mode: str, controller_type: str) -> None:
    """Reject unknown names, which would otherwise run as an unlabelled ``residual_only`` / ``concat`` arm."""
    if mode not in get_args(ControllerMode):
        raise ValueError(f"Unknown mode {mode!r}. Choose from {', '.join(get_args(ControllerMode))}")
    if controller_type not in get_args(ControllerType):
        raise ValueError(f"Unknown controller_type {controller_type!r}. Choose from {', '.join(get_args(ControllerType))}")


@dataclass
class JGARConfig:
    vocab_size: int = 32
    num_classes: int = 2
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 256
    max_seq_len: int = 128
    max_steps: int = 16
    mode: ControllerMode = "jgar_dir"
    controller_type: ControllerType = "concat"
    probe_cadence: int = 1
    hutchinson_probes: int = 1
    detach_diagnostics: bool = True
    halting_threshold: float = 0.5
    prior_lambda: float = 0.2
    kl_beta: float = 0.01
    jac_gamma: float = 0.0
    jac_max_nu: float = 1.5
    fd_step_size: float = 1e-3
    dropout: float = 0.0
    pool: Literal["mean", "last"] = "mean"
    # Task-loss objective for halting modes (``fixed`` always uses its native last-step CE):
    #   "halt"    : sum_t p_t * CE_t                      (PonderNet expected loss; default)
    #   "uniform" : mean_t CE_t                           (uniform deep supervision)
    #   "mix"     : sum_t p_t * CE_t + w * mean_t CE_t     (w = uniform_weight)
    task_loss: TaskLossType = "halt"
    uniform_weight: float = 1.0


@dataclass
class JGAROutput:
    """Container returned by JGARTransformer.forward."""

    step_logits: Tensor  # (B, T_executed, num_classes)
    halting_probs: Tensor  # (B, T_executed) normalized distribution p_t
    expected_steps: Tensor  # (B,) expected depth under p_t
    final_logits: Tensor  # (B, num_classes) weighted or halted output
    diagnostics: Dict[str, List[Tensor]] = field(default_factory=dict)


class RecurrentTransformerBlock(nn.Module):
    """Pre-LN weight-tied Transformer block with persistent input anchor injection."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.anchor_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = dropout

    def _attention(self, x: Tensor) -> Tensor:
        # Pure math attention guarantees compatibility with torch.func.jvp
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=-1)
        if self.training and self.dropout > 0.0:
            attn = F.dropout(attn, p=self.dropout, training=True)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.out_proj(out)

    def forward(self, h: Tensor, anchor: Tensor) -> Tensor:
        # Residual refinement h^(t+1) = h^(t) + G_theta(h^(t), u)
        z = self.norm1(h + self.anchor_proj(anchor))
        h_mid = h + self._attention(z)
        h_next = h_mid + self.ffn(self.norm2(h_mid))
        return h_next

    def residual_update(self, h: Tensor, anchor: Tensor) -> Tensor:
        """Pure residual update G_theta(h, u) = F_theta(h, u) - h without fp32 h+G-h cancellation."""
        z = self.norm1(h + self.anchor_proj(anchor))
        delta_attn = self._attention(z)
        delta_ffn = self.ffn(self.norm2(h + delta_attn))
        return delta_attn + delta_ffn


class HaltingController(nn.Module):
    """Lightweight MLP mapping state and/or diagnostics to halting probability lambda^(t).

    Supports three fusion architectures:
      - "concat"    : v0.1 baseline concatenating [pooled_h, diag]
      - "diag_only" : v0.2 pure-diagnostic gate g_phi(diag) (no hidden state h!)
                      to isolate standalone predictive power of (delta, kappa_G, rho_G)
      - "gated"     : v0.2 balanced dual-branch fusion: logit(h) + logit(LayerNorm(diag))
                      preventing 128-256 hidden dims from drowning out 5 scalar diagnostics
    """

    def __init__(self, d_model: int, diag_dim: int, controller_type: ControllerType = "concat"):
        super().__init__()
        self.controller_type = controller_type
        self.diag_dim = diag_dim
        hidden = max(32, d_model // 2)

        if controller_type == "diag_only":
            in_dim = max(1, diag_dim)
            self.net = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            nn.init.constant_(self.net[-1].bias, -1.5)
        elif controller_type == "gated":
            self.state_branch = nn.Sequential(
                nn.Linear(d_model, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )
            nn.init.constant_(self.state_branch[-1].bias, -1.5)
            if diag_dim > 0:
                self.diag_branch = nn.Sequential(
                    nn.LayerNorm(diag_dim),
                    nn.Linear(diag_dim, 32),
                    nn.GELU(),
                    nn.Linear(32, 1),
                )
                nn.init.zeros_(self.diag_branch[-1].bias)
            else:
                self.diag_branch = None
            # Keep alias for any init callers inspecting controller.net[-1].bias
            self.net = self.state_branch
        else:
            self.net = nn.Sequential(
                nn.Linear(d_model + diag_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )
            nn.init.constant_(self.net[-1].bias, -1.5)

    def forward(self, pooled_h: Tensor, diag: Optional[Tensor] = None) -> Tensor:
        if self.controller_type == "diag_only":
            if diag is None:
                raise ValueError("diag_only controller requires non-None diagnostic tensor")
            return torch.sigmoid(self.net(diag)).squeeze(-1)
        if self.controller_type == "gated":
            logit = self.state_branch(pooled_h)
            if self.diag_branch is not None and diag is not None:
                logit = logit + self.diag_branch(diag)
            return torch.sigmoid(logit).squeeze(-1)
        inp = pooled_h if diag is None else torch.cat([pooled_h, diag], dim=-1)
        return torch.sigmoid(self.net(inp)).squeeze(-1)


class JGARTransformer(nn.Module):
    """Reference implementation of Jacobian-Guided Adaptive Recurrence (JGAR)."""

    DIAG_DIM = 5  # [log delta, log kappa, log nu_F, delta_log_delta, (t+1)/T_max]

    def __init__(self, cfg: JGARConfig):
        super().__init__()
        check_controller(cfg.mode, cfg.controller_type)
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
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
        self.coda_head = nn.Linear(cfg.d_model, cfg.num_classes)

    def forward(
        self,
        tokens: Tensor,
        max_steps: Optional[int] = None,
        early_stop: bool = False,
    ) -> JGAROutput:
        bsz, seq_len = tokens.shape
        device = tokens.device
        t_max = max_steps or self.cfg.max_steps
        eps = 1e-6

        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        u = self.prelude_norm(self.token_emb(tokens) + self.pos_emb(positions))
        h = u

        c_rem = torch.ones(bsz, device=device)
        prev_log_delta = torch.zeros(bsz, device=device)
        cached_kappa = torch.ones(bsz, device=device)
        cached_nu = torch.ones(bsz, device=device)
        cached_rayleigh = torch.zeros(bsz, device=device)

        step_logits_list: List[Tensor] = []
        halt_probs_list: List[Tensor] = []
        diag_trace: Dict[str, List[Tensor]] = {
            "delta": [],
            "kappa": [],
            "nu_f": [],
            "rayleigh": [],
            "lambda": [],
        }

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
                    cached_kappa, cached_rayleigh = residual_jacobian_jvp(
                        step_fn,
                        h,
                        delta_h,
                        detach_inputs=self.cfg.detach_diagnostics,
                        per_token=False,
                        eps=eps,
                    )
                elif self.cfg.mode == "jgar_v2_fd":
                    cached_kappa, cached_rayleigh = residual_jacobian_direct_fd(
                        residual_fn,
                        h,
                        delta_h,
                        step_size=0.5 * self.cfg.fd_step_size,
                        per_token=False,
                        eps=eps,
                    )
                elif self.cfg.mode in ("jgar_dir", "jgar_full"):
                    cached_kappa = directional_contraction_jvp(
                        step_fn,
                        h,
                        delta_h,
                        detach_inputs=self.cfg.detach_diagnostics,
                        eps=eps,
                    )
                elif self.cfg.mode == "jgar_fd":
                    cached_kappa = finite_difference_jvp(
                        step_fn,
                        h,
                        h_next,
                        delta_h,
                        step_size=self.cfg.fd_step_size,
                        eps=eps,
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

            # Build 5D diagnostic vector (zero out unused channels for ablations)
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

            normed_h = self.coda_norm(h_next)
            pooled = normed_h[:, -1, :] if self.cfg.pool == "last" else normed_h.mean(dim=1)
            logits_t = self.coda_head(pooled)
            step_logits_list.append(logits_t)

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
            diag_trace["nu_f"].append(cached_nu if self.cfg.jac_gamma > 0.0 else cached_nu.detach())
            diag_trace["rayleigh"].append(cached_rayleigh.detach())
            diag_trace["lambda"].append(lam.detach())

            h = h_next

            if early_stop and not self.training and self.cfg.mode != "fixed" and t < t_max - 1:
                if (1.0 - c_rem).min().item() >= (1.0 - 1e-2) or lam.min().item() >= self.cfg.halting_threshold:
                    # Re-normalize remaining mass onto the halting step
                    halt_probs_list[-1] = halt_probs_list[-1] + c_rem
                    break

        step_logits = torch.stack(step_logits_list, dim=1)  # (B, T, C)
        halting_probs = torch.stack(halt_probs_list, dim=1)  # (B, T)
        steps_idx = torch.arange(1, halting_probs.shape[1] + 1, device=device, dtype=halting_probs.dtype)
        expected_steps = (halting_probs * steps_idx.unsqueeze(0)).sum(dim=1)
        final_logits = (step_logits * halting_probs.unsqueeze(-1)).sum(dim=1)

        return JGAROutput(
            step_logits=step_logits,
            halting_probs=halting_probs,
            expected_steps=expected_steps,
            final_logits=final_logits,
            diagnostics=diag_trace,
        )


def compute_jgar_loss(
    output: JGAROutput,
    targets: Tensor,
    cfg: JGARConfig,
    kl_weight_override: Optional[float] = None,
) -> Dict[str, Tensor]:
    """Compute composite PonderNet + optional Jacobian stability loss (Eq. 9).

    ``kl_weight_override`` replaces ``cfg.kl_beta`` for this call only (used by
    KL warmup schedules). ``None`` (default) keeps the original behaviour exactly.
    """
    beta = cfg.kl_beta if kl_weight_override is None else float(kl_weight_override)
    bsz, t_steps, num_classes = output.step_logits.shape
    device = output.step_logits.device

    # Expected task cross-entropy over halting distribution p_t
    per_step_ce = F.cross_entropy(
        output.step_logits.reshape(bsz * t_steps, num_classes),
        targets.unsqueeze(1).expand(bsz, t_steps).reshape(bsz * t_steps),
        reduction="none",
    ).view(bsz, t_steps)
    halt_task_loss = (output.halting_probs * per_step_ce).sum(dim=1).mean()
    uniform_task_loss = per_step_ce.mean()
    if cfg.mode == "fixed" or cfg.task_loss == "halt":
        task_loss = halt_task_loss
    elif cfg.task_loss == "uniform":
        task_loss = uniform_task_loss
    elif cfg.task_loss == "mix":
        task_loss = halt_task_loss + cfg.uniform_weight * uniform_task_loss
    else:
        raise ValueError(f"Unknown task_loss: {cfg.task_loss}")

    # KL divergence toward truncated geometric prior p_geo(lambda_p)
    if cfg.mode == "fixed" or beta <= 0.0:
        kl_loss = torch.zeros((), device=device)
    else:
        steps = torch.arange(t_steps, device=device, dtype=output.halting_probs.dtype)
        prior = cfg.prior_lambda * ((1.0 - cfg.prior_lambda) ** steps)
        prior = prior / prior.sum()
        p_clamped = output.halting_probs.clamp_min(1e-8)
        kl_loss = (p_clamped * (p_clamped.log() - prior.clamp_min(1e-8).log().unsqueeze(0))).sum(dim=1).mean()

    # Optional soft Jacobian stability penalty
    if cfg.jac_gamma > 0.0 and len(output.diagnostics["nu_f"]) > 0:
        nu_stack = torch.stack(output.diagnostics["nu_f"], dim=1)
        jac_loss = F.relu(nu_stack - cfg.jac_max_nu).pow(2).mean()
    else:
        jac_loss = torch.zeros((), device=device)

    total = task_loss + beta * kl_loss + cfg.jac_gamma * jac_loss
    return {
        "loss": total,
        "task_loss": task_loss,
        "halt_task_loss": halt_task_loss.detach(),
        "uniform_task_loss": uniform_task_loss.detach(),
        "kl_loss": kl_loss,
        "jac_loss": jac_loss,
        "mean_steps": output.expected_steps.mean(),
    }
