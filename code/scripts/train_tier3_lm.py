#!/usr/bin/env python3
"""Tier 3 Per-Token Adaptive Causal Language Modeling harness for JGAR.

Designed for Colab GPUs (T4 / L4 / A100) and supports:
  - `wikitext2`   : WikiText-2 raw (via HuggingFace `datasets` + `tiktoken` GPT-2 BPE)
  - `tinystories` : TinyStories slice (via HuggingFace `datasets` + `tiktoken` GPT-2 BPE)
  - `synthetic`   : Built-in multi-difficulty Markov/copy-pattern language (offline smoke tests)

Logs validation Perplexity, mean per-token halting depth E[T_i], probe-inclusive
tokens/sec, Spearman correlation between token depth/sensitivity and token surprisal
(-log P(x_{i+1}|x_{<=i})), plus decoded per-token heatmap samples.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from jgar.block_attention import BlockAttentionConfig  # noqa: E402
from jgar.lm import JGARLMConfig, JGARLanguageModel, compute_lm_loss  # noqa: E402
from scripts.train_tier1 import resolve_device, spearman_rank_corr  # noqa: E402


class _ByteTokenizer:
    """Zero-dependency UTF-8 byte tokenizer (vocab=256) for fast WikiText-2 / TinyStories runs."""

    n_vocab = 256
    eot_token = 10  # newline

    def encode_ordinary(self, text: str) -> List[int]:
        return list(text.encode("utf-8", errors="ignore"))

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(ids).decode("utf-8", errors="replace")


def load_lm_tokens(
    dataset_name: str,
    max_train_tokens: int = 1_500_000,
    max_val_tokens: int = 120_000,
    tokenizer_type: str = "gpt2",
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, int, Optional[object]]:
    """Return (train_ids, val_ids, vocab_size, tokenizer_or_None)."""
    if dataset_name == "synthetic":
        # Heterogeneous difficulty synthetic stream mixing easy periodic spans and harder random spans
        rng = random.Random(seed)
        vocab_size = 128

        def make_stream(n_toks: int) -> List[int]:
            out: List[int] = []
            while len(out) < n_toks:
                if rng.random() < 0.5:
                    # Easy low-entropy repeating phrase
                    motif = [rng.randint(1, 16) for _ in range(4)]
                    out.extend(motif * 6)
                else:
                    # Harder associative-recall / higher-entropy span
                    k = rng.randint(17, 63)
                    v = rng.randint(64, 127)
                    filler = [rng.randint(17, 63) for _ in range(rng.randint(4, 10))]
                    out.extend([k, v] + filler + [k, v])
            return out[:n_toks]

        tr = torch.tensor(make_stream(min(max_train_tokens, 80_000)), dtype=torch.long)
        va = torch.tensor(make_stream(min(max_val_tokens, 16_000)), dtype=torch.long)
        return tr, va, vocab_size, None

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            f"Dataset '{dataset_name}' requires `datasets`. Install via: pip install datasets tiktoken"
        ) from exc

    if tokenizer_type == "byte":
        enc = _ByteTokenizer()
    else:
        try:
            import tiktoken
        except ImportError as exc:
            raise ImportError("GPT-2 tokenization requires `tiktoken` (or pass --tokenizer byte).") from exc
        enc = tiktoken.get_encoding("gpt2")
    vocab_size = enc.n_vocab

    if dataset_name == "wikitext2":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        tr_text = "\n".join(t for t in ds["train"]["text"] if t.strip())
        va_text = "\n".join(t for t in ds["validation"]["text"] if t.strip())
        tr_ids = enc.encode_ordinary(tr_text)[:max_train_tokens]
        va_ids = enc.encode_ordinary(va_text)[:max_val_tokens]
    elif dataset_name == "tinystories":
        ds_tr = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        ds_va = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
        tr_ids: List[int] = []
        for row in ds_tr:
            tr_ids.extend(enc.encode_ordinary(row["text"]))
            tr_ids.append(enc.eot_token)
            if len(tr_ids) >= max_train_tokens:
                break
        va_ids: List[int] = []
        for row in ds_va:
            va_ids.extend(enc.encode_ordinary(row["text"]))
            va_ids.append(enc.eot_token)
            if len(va_ids) >= max_val_tokens:
                break
        tr_ids = tr_ids[:max_train_tokens]
        va_ids = va_ids[:max_val_tokens]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return torch.tensor(tr_ids, dtype=torch.long), torch.tensor(va_ids, dtype=torch.long), vocab_size, enc


def _sample_batch(stream: torch.Tensor, batch_size: int, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = stream.shape[0] - seq_len - 1
    starts = torch.randint(0, max_start, (batch_size,))
    offsets = torch.arange(seq_len)
    idx = starts.unsqueeze(1) + offsets.unsqueeze(0)
    x = stream[idx].to(device)
    y = stream[idx + 1].to(device)
    return x, y


def run_lm_experiment(
    mode: str,
    seed: int,
    train_stream: torch.Tensor,
    val_stream: torch.Tensor,
    vocab_size: int,
    tokenizer: Optional[object],
    dataset_name: str = "wikitext2",
    controller_type: str = "concat",
    d_model: int = 256,
    n_heads: int = 8,
    d_ff: int = 1024,
    seq_len: int = 128,
    n_prelude_layers: int = 1,
    n_recurrent_layers: int = 2,
    max_steps: int = 6,
    train_steps: int = 400,
    kl_warmup_steps: int = 150,
    eval_batches: int = 24,
    batch_size: int = 16,
    lr: float = 6e-4,
    probe_cadence: int = 1,
    kl_beta: float = 0.02,
    prior_lambda: float = 0.25,
    detach_diagnostics: bool = True,
    device_str: str = "auto",
    attention_mode: str = "dense",
    block_attention: Optional[BlockAttentionConfig] = None,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    device = torch.device(resolve_device(device_str))

    cfg = JGARLMConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        max_seq_len=seq_len,
        n_prelude_layers=n_prelude_layers,
        n_recurrent_layers=n_recurrent_layers,
        max_steps=max_steps,
        mode=mode,  # type: ignore[arg-type]
        controller_type=controller_type,  # type: ignore[arg-type]
        probe_cadence=probe_cadence,
        detach_diagnostics=detach_diagnostics,
        kl_beta=kl_beta,
        prior_lambda=prior_lambda,
        attention_mode=attention_mode,  # type: ignore[arg-type]
        block_attention=block_attention or BlockAttentionConfig(),
    )
    model = JGARLanguageModel(cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, train_steps))

    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    for step in range(train_steps):
        if kl_warmup_steps <= 0:
            cur_beta = kl_beta
        elif step < kl_warmup_steps:
            cur_beta = 0.0
        else:
            ramp = min(1.0, float(step - kl_warmup_steps + 1) / max(1.0, float(train_steps - kl_warmup_steps) * 0.4))
            cur_beta = kl_beta * ramp

        bx, by = _sample_batch(train_stream, batch_size, seq_len, device)
        optimizer.zero_grad(set_to_none=True)
        out = model(bx, max_steps=max_steps)
        losses = compute_lm_loss(out, by, cfg, kl_weight_override=cur_beta)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - t0
    train_peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    train_tok_per_sec = (train_steps * batch_size * seq_len) / max(1e-6, train_seconds)

    # Validation pass: compute PPL, per-token depth, surprisal correlation, and sample text heatmap
    model.eval()
    nll_sum = 0.0
    tok_total = 0
    all_steps: List[float] = []
    all_surprisal: List[float] = []
    all_mean_kappa: List[float] = []
    delta_traj: List[List[float]] = []
    kappa_traj: List[List[float]] = []
    rayleigh_traj: List[List[float]] = []
    sample_heatmap: Optional[Dict[str, object]] = None

    if device.type == "cuda":
        torch.cuda.synchronize()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_eval = time.perf_counter()

    n_val_chunks = max(1, min(eval_batches, (val_stream.shape[0] - 1) // (batch_size * seq_len)))
    with torch.no_grad():
        for b_idx in range(n_val_chunks):
            offset = b_idx * batch_size * seq_len
            chunk = val_stream[offset : offset + batch_size * seq_len + 1]
            if chunk.shape[0] < batch_size * seq_len + 1:
                break
            bx = chunk[:-1].view(batch_size, seq_len).to(device)
            by = chunk[1:].view(batch_size, seq_len).to(device)
            with torch.enable_grad():
                out = model(bx, max_steps=max_steps)
            logits = out.final_logits.detach()
            surp = F.cross_entropy(logits.reshape(-1, vocab_size), by.reshape(-1), reduction="none").view(batch_size, seq_len)
            nll_sum += float(surp.sum().item())
            tok_total += int(by.numel())

            exp_steps = out.expected_steps.detach()  # (B, L)
            kappa_stack = torch.stack(out.diagnostics["kappa"], dim=0).mean(dim=0)  # (B, L)

            # Cap Spearman sample size for fast pure-Python ranking
            if len(all_steps) < 4096:
                all_steps.extend(exp_steps.reshape(-1).cpu().tolist()[: 4096 - len(all_steps)])
                all_surprisal.extend(surp.reshape(-1).cpu().tolist()[: 4096 - len(all_surprisal)])
                all_mean_kappa.extend(kappa_stack.reshape(-1).cpu().tolist()[: 4096 - len(all_mean_kappa)])

            delta_traj.append([d.mean().item() for d in out.diagnostics["delta"]])
            kappa_traj.append([k.mean().item() for k in out.diagnostics["kappa"]])
            rayleigh_traj.append([rq.mean().item() for rq in out.diagnostics["rayleigh"]])

            if sample_heatmap is None and b_idx == 0:
                tok_ids = bx[0, :64].cpu().tolist()
                tok_strs = [tokenizer.decode([tid]) for tid in tok_ids] if tokenizer is not None else [str(tid) for tid in tok_ids]
                sample_heatmap = {
                    "tokens": tok_strs,
                    "expected_steps": [round(x, 3) for x in exp_steps[0, :64].cpu().tolist()],
                    "surprisal": [round(x, 3) for x in surp[0, :64].cpu().tolist()],
                    "mean_kappa": [round(x, 3) for x in kappa_stack[0, :64].cpu().tolist()],
                }

    if device.type == "cuda":
        torch.cuda.synchronize()
    eval_seconds = time.perf_counter() - t_eval
    eval_peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    val_nll = nll_sum / max(1, tok_total)
    val_ppl = math.exp(min(20.0, val_nll))

    return {
        "dataset": dataset_name,
        "mode": mode,
        "attention_mode": attention_mode,
        "torch_version": torch.__version__,
        "executed_recurrent_steps": max_steps,
        "train_peak_cuda_allocated_bytes": train_peak_bytes,
        "eval_peak_cuda_allocated_bytes": eval_peak_bytes,
        "seed": seed,
        "device": str(device),
        "params": param_count,
        "train_seconds": round(train_seconds, 2),
        "train_tok_per_sec": round(train_tok_per_sec, 1),
        "eval_tok_per_sec": round(tok_total / max(1e-6, eval_seconds), 1),
        "config": asdict(cfg),
        "val": {
            "nll": round(val_nll, 4),
            "perplexity": round(val_ppl, 2),
            "mean_steps": round(sum(all_steps) / max(1, len(all_steps)), 3),
            "steps_surprisal_spearman": round(spearman_rank_corr(all_steps, all_surprisal), 4),
            "kappa_surprisal_spearman": round(spearman_rank_corr(all_mean_kappa, all_surprisal), 4),
            "trajectory_delta": [round(sum(col) / len(col), 4) for col in zip(*delta_traj)] if delta_traj else [],
            "trajectory_kappa": [round(sum(col) / len(col), 4) for col in zip(*kappa_traj)] if kappa_traj else [],
            "trajectory_rayleigh": [round(sum(col) / len(col), 4) for col in zip(*rayleigh_traj)] if rayleigh_traj else [],
        },
        "sample_heatmap": sample_heatmap,
    }


def format_lm_markdown(results: List[Dict[str, object]]) -> str:
    grouped: Dict[Tuple[str, str], List[Dict[str, object]]] = {}
    for r in results:
        grouped.setdefault((str(r["mode"]), str(r.get("attention_mode", "dense"))), []).append(r)

    def fmt(vals: List[float], dec: int = 2) -> str:
        m = statistics.mean(vals)
        return f"{m:.{dec}f}" if len(vals) < 2 else f"{m:.{dec}f} ± {statistics.stdev(vals):.{dec}f}"

    lines = [
        "| Mode | Attention | Params | Val PPL ↓ | Mean Steps $\\bar{T}$ | $\\rho(\\mathbb{E}[T_i], \\text{surprisal})$ | $\\rho(\\kappa_i, \\text{surprisal})$ | Train tok/s | Eval tok/s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (mode, attention), rows in grouped.items():
        params = int(rows[0]["params"])  # type: ignore[arg-type]
        lines.append(
            f"| `{mode}` | `{attention}` | {params:,} | "
            f"{fmt([float(r['val']['perplexity']) for r in rows], 2)} | "  # type: ignore[index]
            f"{fmt([float(r['val']['mean_steps']) for r in rows], 2)} | "  # type: ignore[index]
            f"{fmt([float(r['val']['steps_surprisal_spearman']) for r in rows], 3)} | "  # type: ignore[index]
            f"{fmt([float(r['val']['kappa_surprisal_spearman']) for r in rows], 3)} | "  # type: ignore[index]
            f"{fmt([float(r['train_tok_per_sec']) for r in rows], 0)} | "
            f"{fmt([float(r['eval_tok_per_sec']) for r in rows], 0)} |"
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Tier 3 Per-Token Adaptive Causal LM benchmarks.")
    p.add_argument("--dataset", choices=("wikitext2", "tinystories", "synthetic"), default="wikitext2")
    p.add_argument("--tokenizer", choices=("gpt2", "byte"), default="gpt2")
    p.add_argument("--modes", default="fixed,pondernet,residual_only,random_probe,jgar_fd,jgar_dir")
    p.add_argument("--attention-modes", default="dense", help="dense,block_summary,dense_rope,local_rope,hierarchical")
    p.add_argument("--attention-block-size", type=int, default=16)
    p.add_argument("--query-group-size", type=int, default=1)
    p.add_argument("--no-variance-correction", action="store_true")
    p.add_argument("--attention-sinks", type=int, default=4)
    p.add_argument("--attention-recent-blocks", type=int, default=1)
    p.add_argument("--attention-retrieved-blocks", type=int, default=2)
    p.add_argument("--controller-type", default="concat", choices=("concat", "diag_only", "gated"))
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--n-prelude-layers", type=int, default=1)
    p.add_argument("--n-recurrent-layers", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=6)
    p.add_argument("--train-steps", type=int, default=400)
    p.add_argument("--kl-warmup-steps", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--probe-cadence", type=int, default=1)
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--prior-lambda", type=float, default=0.25)
    p.add_argument("--max-train-tokens", type=int, default=1_500_000)
    p.add_argument("--max-val-tokens", type=int, default=120_000)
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
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = _parse_seeds(args.seeds)
    attention_modes = [a.strip() for a in args.attention_modes.split(",") if a.strip()]
    if not attention_modes or any(a not in ("dense", "block_summary", "dense_rope", "local_rope", "hierarchical") for a in attention_modes):
        raise ValueError("unknown attention mode")
    block_config = BlockAttentionConfig(args.attention_block_size, args.attention_sinks,
                                        args.attention_recent_blocks, args.attention_retrieved_blocks,
                                        args.query_group_size, not args.no_variance_correction)

    print(f"Loading dataset '{args.dataset}' (tokenizer={args.tokenizer})...", flush=True)
    train_stream, val_stream, vocab_size, tokenizer = load_lm_tokens(
        args.dataset,
        max_train_tokens=args.max_train_tokens,
        max_val_tokens=args.max_val_tokens,
        tokenizer_type=args.tokenizer,
    )
    print(f"Loaded {train_stream.numel():,} train tokens, {val_stream.numel():,} val tokens (vocab={vocab_size:,}).", flush=True)

    out_path = Path(args.output_json) if args.output_json else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, object]] = []
    for attention_mode in attention_modes:
        for mode in modes:
            for seed in seeds:
                res = run_lm_experiment(
                    mode=mode,
                    seed=seed,
                    train_stream=train_stream,
                    val_stream=val_stream,
                    vocab_size=vocab_size,
                    tokenizer=tokenizer,
                    dataset_name=args.dataset,
                    controller_type=args.controller_type,
                    d_model=args.d_model,
                    n_heads=args.n_heads,
                    d_ff=args.d_ff,
                    seq_len=args.seq_len,
                    n_prelude_layers=args.n_prelude_layers,
                    n_recurrent_layers=args.n_recurrent_layers,
                    max_steps=args.max_steps,
                    train_steps=args.train_steps,
                    kl_warmup_steps=args.kl_warmup_steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    probe_cadence=args.probe_cadence,
                    kl_beta=args.kl_beta,
                    prior_lambda=args.prior_lambda,
                    device_str=args.device,
                    attention_mode=attention_mode,
                    block_attention=block_config,
                )
                results.append(res)
                print(
                    f"[{args.dataset} | {attention_mode} | {mode:13s} | seed={seed:2d}] "
                    f"PPL={res['val']['perplexity']:6.2f} "  # type: ignore[index]
                    f"steps={res['val']['mean_steps']:4.2f} "  # type: ignore[index]
                    f"rho(T,surp)={res['val']['steps_surprisal_spearman']:+.3f} "  # type: ignore[index]
                    f"rho(k,surp)={res['val']['kappa_surprisal_spearman']:+.3f} "  # type: ignore[index]
                    f"({res['train_tok_per_sec']:.0f} tok/s, {res['train_seconds']}s)",
                    flush=True,
                )
                if out_path is not None:
                    out_path.write_text(json.dumps(results, indent=2))

    print("\n### Tier 3 Causal LM Markdown Summary\n", flush=True)
    print(format_lm_markdown(results), flush=True)

    if out_path is not None:
        print(f"\nSaved full JSON results to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
