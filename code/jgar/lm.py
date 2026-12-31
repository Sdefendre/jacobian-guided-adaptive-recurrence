"""Tier 3 Benchmark: Per-Token Adaptive Causal Language Model (JGAR-LM).

Implements a weight-tied causal Recurrent Transformer with **true per-token
adaptive halting** driven by per-token state-space progress delta_i^(t) and
per-token matrix-free JVP / finite-difference sensitivity kappa_i^(t).

A single forward-mode JVP (or single perturbed forward pass for `jgar_fd`)
yields sensitivity norms for ALL L tokens simultaneously at zero extra calls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .block_attention import BlockAttentionConfig, block_summary_attention
from .hierarchical import HierarchicalCache, rope_reference
from .model import ControllerMode, ControllerType, HaltingController
from .probes import (
    directional_contraction_jvp,
    hutchinson_frobenius_jvp,
    residual_jacobian_direct_fd,
    residual_jacobian_fd,
    residual_jacobian_jvp,
)


@dataclass
class JGARLMConfig:
    vocab_size: int = 50257  # GPT-2 BPE default; set 256 for byte-level
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 1024
    max_seq_len: int = 256
    n_prelude_layers: int = 1
    n_recurrent_layers: int = 2
    max_steps: int = 6
    mode: ControllerMode = "jgar_fd"
    controller_type: ControllerType = "concat"
    probe_cadence: int = 1
    hutchinson_probes: int = 1
    detach_diagnostics: bool = True
    prior_lambda: float = 0.25
    kl_beta: float = 0.02
    fd_step_size: float = 1e-3
    dropout: float = 0.0
    attention_mode: Literal["dense", "block_summary", "dense_rope", "local_rope", "hierarchical"] = "dense"
    block_attention: BlockAttentionConfig = field(default_factory=BlockAttentionConfig)


@dataclass
class JGARLMOutput:
    step_logits: Tensor  # (B, T, L, V)
    halting_probs: Tensor  # (B, T, L) per-token halting distribution p_{t,i}
    expected_steps: Tensor  # (B, L) per-token expected depth E[T_i]
    final_logits: Tensor  # (B, L, V) expected readout over halting steps
    diagnostics: Dict[str, List[Tensor]] = field(default_factory=dict)  # each (B, L)


class CausalTransformerLayer(nn.Module):
    """Pre-LN causal Transformer layer using pure math attention (JVP-safe)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq_len: int, dropout: float = 0.0,
                 attention_mode: str = "dense", block_attention: Optional[BlockAttentionConfig] = None):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        if attention_mode not in ("dense", "block_summary", "dense_rope", "local_rope", "hierarchical"):
            raise ValueError("unknown attention mode")
        if attention_mode != "dense" and dropout != 0.0:
            raise ValueError("experimental attention requires dropout=0")
        self.attention_mode = attention_mode
        self.block_attention = block_attention or BlockAttentionConfig()

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

        mask = (torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
                if attention_mode == "dense" else None)
        self.register_buffer("_causal_mask", mask, persistent=False)

    def _attend(self, q: Tensor, k: Tensor, v: Tensor, cache=None) -> Tensor:
        if self.attention_mode == "hierarchical":
            memory = cache if cache is not None else HierarchicalCache(self.block_attention, packed=False)
            return memory.append(q, k, v)
        if self.attention_mode in ("dense_rope", "local_rope"):
            return rope_reference(q, k, v, self.block_attention, self.attention_mode == "local_rope")
        if self.attention_mode == "block_summary":
            return block_summary_attention(q, k, v, self.block_attention)
        seq_len = q.shape[-2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self._causal_mask[:seq_len, :seq_len], -1e9)
        attn = F.softmax(scores, dim=-1)
        if self.training and self.dropout > 0.0:
            attn = F.dropout(attn, p=self.dropout, training=True)
        return torch.matmul(attn, v)

    def forward(self, x: Tensor, cache=None) -> Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        out = self._attend(q, k, v, cache).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.out_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x

    def residual_update(self, x: Tensor, cache=None) -> Tensor:
        """Pure layer residual update (attn + ffn) without fp32 skip cancellation."""
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        out = self._attend(q, k, v, cache).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        delta_attn = self.out_proj(out)
        delta_ffn = self.ffn(self.norm2(x + delta_attn))
        return delta_attn + delta_ffn


class CausalRecurrentCore(nn.Module):
    """Multi-layer weight-tied causal recurrent block with input anchor injection."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int, max_seq_len: int, dropout: float = 0.0,
                 attention_mode: str = "dense", block_attention: Optional[BlockAttentionConfig] = None):
        super().__init__()
        self.anchor_proj = nn.Linear(d_model, d_model)
        self.layers = nn.ModuleList(
            [CausalTransformerLayer(d_model, n_heads, d_ff, max_seq_len, dropout, attention_mode, block_attention) for _ in range(n_layers)]
        )

    def forward(self, h: Tensor, anchor: Tensor, caches=None) -> Tensor:
        x = h + self.anchor_proj(anchor)
        for i, layer in enumerate(self.layers):
            x = layer(x, None if caches is None else caches[i])
        return x

    def residual_update(self, h: Tensor, anchor: Tensor, caches=None) -> Tensor:
        """Pure multi-layer update G(h, u) = F(h, u) - h without fp32 h+G-h cancellation."""
        delta = self.anchor_proj(anchor)
        for i, layer in enumerate(self.layers):
            delta = delta + layer.residual_update(h + delta, None if caches is None else caches[i])
        return delta


class JGARLanguageModel(nn.Module):
    """Causal Recurrent Transformer with Per-Token Jacobian-Guided Halting."""

    DIAG_DIM = 5

    def __init__(self, cfg: JGARLMConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.prelude = nn.ModuleList(
            [
                CausalTransformerLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.max_seq_len, cfg.dropout,
                                       cfg.attention_mode, cfg.block_attention)
                for _ in range(cfg.n_prelude_layers)
            ]
        )
        self.prelude_norm = nn.LayerNorm(cfg.d_model)
        self.core = CausalRecurrentCore(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=cfg.n_recurrent_layers,
            max_seq_len=cfg.max_seq_len,
            dropout=cfg.dropout,
            attention_mode=cfg.attention_mode,
            block_attention=cfg.block_attention,
        )

        diag_dim = 0 if cfg.mode in ("pondernet", "fixed") else self.DIAG_DIM
        ctrl_type: ControllerType = "concat" if cfg.mode in ("pondernet", "fixed") else cfg.controller_type
        self.controller = HaltingController(cfg.d_model, diag_dim, controller_type=ctrl_type)
        self.coda_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # GPT-2 standard initialization (critical when weight-tying token_emb and lm_head!)
        self.apply(self._init_weights)
        # Re-initialize small diagnostic controller with clean Xavier gain so 5D features aren't crushed by 0.02 std
        if ctrl_type in ("diag_only", "gated"):
            for m in self.controller.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        # Preserve negative halting-gate bias so pondering does not collapse at step 1
        nn.init.constant_(self.controller.net[-1].bias, -1.5)
        # Weight tying between input embeddings and output unembedding head
        self.lm_head.weight = self.token_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _per_token_fd_kappa(
        self,
        step_fn,
        h: Tensor,
        h_next: Tensor,
        delta_h: Tensor,
        eps: float = 1e-6,
    ) -> Tensor:
        """Per-token directional sensitivity via 1 perturbed forward pass.

        Normalizes each token's perturbation vector independently to unit norm so
        causal token i only depends on positions <= i (strictly preserving causality!).
        """
        with torch.no_grad():
            d_det = delta_h.detach()
            tok_norms = d_det.norm(dim=-1, keepdim=True).clamp_min(eps)
            u_hat = d_det / tok_norms  # (B, L, d), each token unit norm
            h_pert = step_fn(h.detach() + self.cfg.fd_step_size * u_hat)
            approx = (h_pert - h_next.detach()) / self.cfg.fd_step_size
            return approx.norm(dim=-1)  # (B, L)

    def _per_token_jvp_kappa(self, step_fn, h: Tensor, delta_h: Tensor, eps: float = 1e-6) -> Tensor:
        """Per-token directional sensitivity via 1 causal forward-mode JVP.

        Normalizes each token tangent independently to unit norm so token i's
        JVP norm is strictly causal (zero information leakage from future tokens).
        """
        primal = h.detach() if self.cfg.detach_diagnostics else h
        d_in = delta_h.detach() if self.cfg.detach_diagnostics else delta_h
        u_hat = d_in / d_in.norm(dim=-1, keepdim=True).clamp_min(eps)
        _, jvp_out = torch.func.jvp(step_fn, (primal,), (u_hat,))
        return jvp_out.norm(dim=-1)  # (B, L)

    def new_cache(self):
        """Create independent histories for one eval stream, including FD probes."""
        if self.cfg.attention_mode != "hierarchical" or self.cfg.mode not in (
                "fixed", "residual_only", "pondernet", "jgar_fd", "jgar_v2_fd"):
            raise ValueError("streaming requires hierarchical attention and a deterministic fixed, gate or FD mode")
        def layers(modules):
            return [HierarchicalCache(self.cfg.block_attention) for _ in modules]
        return {"owner": self, "length": 0, "prelude": layers(self.prelude),
                "core": [layers(self.core.layers) for _ in range(self.cfg.max_steps)],
                "probe": [layers(self.core.layers) for _ in range(self.cfg.max_steps)]}

    def forward(self, tokens: Tensor, max_steps: Optional[int] = None, *, cache=None) -> JGARLMOutput:
        bsz, seq_len = tokens.shape
        device = tokens.device
        t_max = max_steps or self.cfg.max_steps
        eps = 1e-6

        if cache is not None:
            if self.training or torch.is_grad_enabled() or cache["owner"] is not self or t_max != self.cfg.max_steps:
                raise ValueError("use this model's cache under eval/no_grad with configured depth")
            if cache["length"] and cache["batch"] != bsz:
                raise ValueError("batch changed during decoding")
            cache["batch"] = bsz
        u = self.token_emb(tokens)
        if self.cfg.attention_mode in ("dense", "block_summary"):
            positions = torch.arange(seq_len, device=device).unsqueeze(0)
            u = u + self.pos_emb(positions)
        for i, layer in enumerate(self.prelude):
            u = layer(u, None if cache is None else cache["prelude"][i])
        u = self.prelude_norm(u)
        h = u

        c_rem = torch.ones(bsz, seq_len, device=device)
        prev_log_delta = torch.zeros(bsz, seq_len, device=device)
        cached_kappa = torch.ones(bsz, seq_len, device=device)
        cached_nu = torch.ones(bsz, seq_len, device=device)
        cached_rayleigh = torch.zeros(bsz, seq_len, device=device)

        step_logits_list: List[Tensor] = []
        halt_probs_list: List[Tensor] = []
        diag_trace: Dict[str, List[Tensor]] = {"delta": [], "kappa": [], "nu_f": [], "rayleigh": [], "lambda": []}

        def step_fn(state: Tensor) -> Tensor:
            return self.core(state, u, None if cache is None else cache["probe"][t])

        def residual_fn(state: Tensor) -> Tensor:
            return self.core.residual_update(state, u, None if cache is None else cache["probe"][t])

        for t in range(t_max):
            history = None if cache is None else cache["core"][t]
            if self.cfg.mode == "jgar_v2_fd":
                delta_h = self.core.residual_update(h, u, history)
                h_next = h + delta_h
            else:
                h_next = self.core(h, u, history)
                delta_h = h_next - h
            # Strictly causal per-token progress delta_i^(t)
            delta = delta_h.norm(dim=-1) / (h.norm(dim=-1) + eps)  # (B, L)

            should_probe = (t % max(1, self.cfg.probe_cadence)) == 0
            if should_probe:
                if self.cfg.mode == "jgar_v2_dir":
                    cached_kappa, cached_rayleigh = residual_jacobian_jvp(
                        step_fn, h, delta_h, detach_inputs=self.cfg.detach_diagnostics, per_token=True, eps=eps
                    )
                elif self.cfg.mode == "jgar_v2_fd":
                    cached_kappa, cached_rayleigh = residual_jacobian_direct_fd(
                        residual_fn, h, delta_h, step_size=0.5 * self.cfg.fd_step_size, per_token=True, eps=eps
                    )
                elif self.cfg.mode in ("jgar_dir", "jgar_full"):
                    cached_kappa = self._per_token_jvp_kappa(step_fn, h, delta_h, eps=eps)
                elif self.cfg.mode == "jgar_fd":
                    cached_kappa = self._per_token_fd_kappa(step_fn, h, h_next, delta_h, eps=eps)
                elif self.cfg.mode == "random_probe":
                    cached_kappa = torch.exp(torch.randn(bsz, seq_len, device=device) * 0.25)
                    cached_rayleigh = torch.randn(bsz, seq_len, device=device) * 0.25

                if self.cfg.mode in ("jgar_hutch", "jgar_full"):
                    cached_nu = hutchinson_frobenius_jvp(
                        step_fn,
                        h,
                        num_probes=self.cfg.hutchinson_probes,
                        detach_inputs=self.cfg.detach_diagnostics,
                        per_token=True,
                        eps=eps,
                    )
                elif self.cfg.mode == "random_probe":
                    cached_nu = torch.exp(torch.randn(bsz, seq_len, device=device) * 0.25)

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
            s_vec = torch.stack([log_delta, kappa_feat, third_feat, accel, step_frac], dim=-1)  # (B, L, 5)
            if self.cfg.detach_diagnostics:
                s_vec = s_vec.detach()

            normed = self.coda_norm(h_next)  # (B, L, d)
            logits_t = self.lm_head(normed)  # (B, L, V)
            step_logits_list.append(logits_t)

            if self.cfg.mode == "fixed":
                lam = torch.ones(bsz, seq_len, device=device) if t == t_max - 1 else torch.zeros(bsz, seq_len, device=device)
            elif self.cfg.mode == "pondernet":
                lam = self.controller(normed, None)  # (B, L)
            else:
                lam = self.controller(normed, s_vec)  # (B, L)

            p_t = c_rem if t == t_max - 1 else c_rem * lam
            c_rem = c_rem * (1.0 - lam)
            halt_probs_list.append(p_t)

            diag_trace["delta"].append(delta.detach())
            diag_trace["kappa"].append(cached_kappa.detach())
            diag_trace["nu_f"].append(cached_nu.detach())
            diag_trace["rayleigh"].append(cached_rayleigh.detach())
            diag_trace["lambda"].append(lam.detach())
            h = h_next

        step_logits = torch.stack(step_logits_list, dim=1)  # (B, T, L, V)
        halting_probs = torch.stack(halt_probs_list, dim=1)  # (B, T, L)
        steps_idx = torch.arange(1, halting_probs.shape[1] + 1, device=device, dtype=halting_probs.dtype)
        expected_steps = (halting_probs * steps_idx.view(1, -1, 1)).sum(dim=1)  # (B, L)
        final_logits = (step_logits * halting_probs.unsqueeze(-1)).sum(dim=1)  # (B, L, V)

        if cache is not None:
            cache["length"] += seq_len
        return JGARLMOutput(
            step_logits=step_logits,
            halting_probs=halting_probs,
            expected_steps=expected_steps,
            final_logits=final_logits,
            diagnostics=diag_trace,
        )


def compute_lm_loss(
    output: JGARLMOutput,
    targets: Tensor,
    cfg: JGARLMConfig,
    kl_weight_override: Optional[float] = None,
) -> Dict[str, Tensor]:
    """Per-token expected next-token cross-entropy + PonderNet KL prior."""
    bsz, t_steps, seq_len, vocab = output.step_logits.shape
    device = output.step_logits.device

    # Compute per-step per-token NLL efficiently without materializing huge extras
    per_step_nll = []
    flat_targets = targets.reshape(-1)
    for t in range(t_steps):
        nll_t = F.cross_entropy(
            output.step_logits[:, t].reshape(-1, vocab),
            flat_targets,
            reduction="none",
        ).view(bsz, seq_len)
        per_step_nll.append(nll_t)
    nll_stack = torch.stack(per_step_nll, dim=1)  # (B, T, L)
    task_loss = (output.halting_probs * nll_stack).sum(dim=1).mean()

    # Exact final-mixture NLL for clean perplexity reporting
    with torch.no_grad():
        final_nll = F.cross_entropy(output.final_logits.reshape(-1, vocab), flat_targets)

    beta = cfg.kl_beta if kl_weight_override is None else kl_weight_override
    if cfg.mode == "fixed" or beta <= 0.0:
        kl_loss = torch.zeros((), device=device)
    else:
        steps = torch.arange(t_steps, device=device, dtype=output.halting_probs.dtype)
        prior = cfg.prior_lambda * ((1.0 - cfg.prior_lambda) ** steps)
        prior = prior / prior.sum()
        p_clamped = output.halting_probs.clamp_min(1e-8)
        kl_loss = (p_clamped * (p_clamped.log() - prior.clamp_min(1e-8).log().view(1, -1, 1))).sum(dim=1).mean()

    return {
        "loss": task_loss + beta * kl_loss,
        "task_loss": task_loss,
        "final_nll": final_nll,
        "kl_loss": kl_loss,
        "mean_steps": output.expected_steps.mean(),
    }
