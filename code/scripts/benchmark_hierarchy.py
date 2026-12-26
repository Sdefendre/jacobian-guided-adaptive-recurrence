"""Paired CPU smoke benchmarks. Run with PYTHONPATH=code from the repo root."""

import argparse
import json
import math
import platform
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch
from jgar.block_attention import BlockAttentionConfig
from jgar.hierarchical import HierarchicalCache, frequencies, rotate

from scripts.train_tier3_lm import load_lm_tokens, run_lm_experiment

LENGTHS = (512, 1024, 4096)
CFG = BlockAttentionConfig(64, 4, 1, 2)
ARMS = ("dense", "block_summary", "dense_rope", "local_rope", "hierarchical")


def train(seed, length, arm):
    train_ids, val_ids, vocab, _ = load_lm_tokens("synthetic", 65536, 16000)
    result = run_lm_experiment(
        "jgar_v2_fd",
        seed,
        train_ids,
        val_ids,
        vocab,
        None,
        dataset_name="synthetic",
        d_model=32,
        n_heads=2,
        d_ff=64,
        seq_len=length,
        n_prelude_layers=0,
        n_recurrent_layers=1,
        max_steps=2,
        train_steps=12,
        kl_warmup_steps=3,
        batch_size=1,
        eval_batches=3,
        device_str="cpu",
        attention_mode=arm,
        block_attention=CFG,
    )
    return {
        k: result[k]
        for k in ("params", "train_tok_per_sec", "eval_tok_per_sec", "executed_recurrent_steps")
    } | {
        "length": length,
        "seed": seed,
        "arm": arm,
        **{k: result["val"][k] for k in ("perplexity", "mean_steps", "nll")},
    }


@torch.no_grad()
def decode(seed, length, cfg):
    """Compare streaming single-layer attention, then probe isolated distant bindings."""
    torch.manual_seed(seed)
    d = 64
    q, k, v = [torch.randn(1, 2, length, d) for _ in range(3)]
    theta = frequencies(q)
    p = torch.arange(length)
    cache = HierarchicalCache(cfg)
    prefix = length - 80
    cache.prime(k[:, :, :prefix], v[:, :, :prefix])
    rotated = torch.empty_like(k)
    rotated[:, :, :prefix] = rotate(k[:, :, :prefix], p[:prefix], theta)
    dense_v = torch.empty_like(v)
    dense_v[:, :, :prefix] = v[:, :, :prefix]
    dense_times, packed_times = [], []
    for t in range(prefix, length):
        sl = slice(t, t + 1)
        qt, kt, vt = q[:, :, sl], k[:, :, sl], v[:, :, sl]
        start = time.perf_counter_ns()
        rotated[:, :, sl] = rotate(kt, p[sl], theta)
        dense_v[:, :, sl] = vt
        score = rotate(qt, p[sl], theta) @ rotated[:, :, : t + 1].transpose(-1, -2)
        out = (score / math.sqrt(d)).softmax(-1) @ dense_v[:, :, : t + 1]
        dense_times.append(time.perf_counter_ns() - start)
        start = time.perf_counter_ns()
        result = cache.append(qt, kt, vt)
        packed_times.append(time.perf_counter_ns() - start)
        assert out.isfinite().all() and result.isfinite().all()

    # Each independent head contains one planted key and random one-hot values.
    # Slowest rotary pairs keep content similarity across the target distances.
    trials = 32
    k = torch.randn(1, trials, length, d)
    v = torch.nn.functional.one_hot(torch.randint(d, (1, trials, length)), d).float()
    query = torch.randn(1, trials, 1, d)
    query[..., :-8] = 0
    query = torch.nn.functional.normalize(query, dim=-1) * 10
    target = 4 + torch.randint(length // 2 - 4, (trials,))
    heads = torch.arange(trials)
    k[0, heads, target] = query[0, :, 0] * 2
    labels = v[0, heads, target].argmax(-1)
    scores = rotate(query, p[-1:], theta) @ rotate(k, p, theta).transpose(-1, -2)
    dense = (scores / math.sqrt(d)).softmax(-1) @ v
    # Build the archive on the prefix, then query only the final position.
    recall = HierarchicalCache(cfg)
    recall.prime(k[:, :, :-1], v[:, :, :-1])
    read = recall.append(query, k[:, :, -1:], v[:, :, -1:])
    selected = recall._retrieve(query, theta)[0, :, 0]
    hit = (selected == ((target - cfg.sink_tokens) // cfg.block_size)[:, None]).any(-1)
    return {
        "seed": seed,
        "length": length,
        "block_size": cfg.block_size,
        "retrieved": cfg.retrieved_blocks,
        "dense_bytes": rotated.nbytes + dense_v.nbytes,
        "packed_bytes": cache.storage_bytes(),
        "roots": len(cache.nodes),
        "dense_us": statistics.mean(dense_times[16:]) / 1000,
        "packed_us": statistics.mean(packed_times[16:]) / 1000,
        "trials": trials,
        "target_blocks_found": int(hit.sum()),
        "dense_correct": int((dense[0, :, 0].argmax(-1) == labels).sum()),
        "packed_correct": int((read[0, :, 0].argmax(-1) == labels).sum()),
    }


@torch.no_grad()
def prefill(seed, length):
    """Isolate full-sequence attention latency vs PyTorch's optimized baseline."""
    torch.manual_seed(seed)
    q, k, v = [torch.randn(1, 2, length, 16) for _ in range(3)]
    p = torch.arange(length)
    theta = frequencies(q)

    def dense():
        return torch.nn.functional.scaled_dot_product_attention(
            rotate(q, p, theta), rotate(k, p, theta), v, is_causal=True
        )

    def hierarchy():
        return HierarchicalCache(CFG, packed=False).append(q, k, v)

    timings = {}
    for fn in [dense, hierarchy] if seed % 2 == 0 else [hierarchy, dense]:
        assert fn().isfinite().all()
        times = []
        for _ in range(3):
            start = time.perf_counter_ns()
            fn()
            times.append((time.perf_counter_ns() - start) / 1e6)
        timings[fn.__name__ + "_ms"] = statistics.median(times)
    return {"seed": seed, "length": length, **timings}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=["train", "decode", "prefill"], default="train")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    data = {
        "torch": torch.__version__,
        "platform": platform.platform(),
        "suite": args.suite,
        "rows": rows,
    }
    if args.suite == "train":
        train(99, 128, "dense_rope")  # warm up optimizer/imports
    for seed in range(5):
        for length in LENGTHS:
            if args.suite == "train":
                if length == 4096 and seed > 0:
                    continue
                for arm in ARMS[seed:] + ARMS[:seed]:
                    rows.append(train(seed, length, arm))
                    print(rows[-1], flush=True)
            elif args.suite == "prefill":
                rows.append(prefill(seed, length))
            else:
                for size in (64, 16, 8, 4):
                    rows.append(
                        decode(seed, length, replace(CFG, block_size=size, retrieved_blocks=128 // size))
                    )
            args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
