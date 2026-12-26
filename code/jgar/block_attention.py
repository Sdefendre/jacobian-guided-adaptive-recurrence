"""Causal block retrieval + mass-weighted mean summaries (experimental).

An intentionally unfused reference inspired by the supplied memory-attention
formula. Uses the LM's existing learned positions, not RoPE, and does not
quantize or persist a KV cache. No claimed memory/latency gain.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class BlockAttentionConfig:
    block_size: int = 16
    sink_tokens: int = 4
    recent_blocks: int = 1  # preceding full blocks, plus the current block
    retrieved_blocks: int = 2
    query_group_size: int = 1
    variance_correction: bool = True

    def __post_init__(self) -> None:
        if self.query_group_size < 1:
            raise ValueError("query_group_size must be positive")
        if self.block_size < 1 or min(self.sink_tokens, self.recent_blocks, self.retrieved_blocks) < 0:
            raise ValueError("block_size must be positive and other counts nonnegative")


def block_summary_attention(q: Tensor, k: Tensor, v: Tensor, cfg: BlockAttentionConfig) -> Tensor:
    """Return causal attention for equally shaped (batch, heads, length, dim).

    Exact sink/recent keys and query-selected older blocks share one softmax
    with one mean-K/V summary per unretrieved block. Adding log(block_size)
    preserves the mass of a block of identical keys. Selection is discrete
    (piecewise differentiable); no gradients through the ranking itself.
    """
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or q.shape[-2] == 0:
        raise ValueError("q, k, v must have the same nonempty (B,H,L,D) shape")
    batch, heads, length, dim = q.shape
    scale = math.sqrt(dim)
    sink = min(cfg.sink_tokens, length)
    block = cfg.block_size
    full = (length - sink) // block
    # Only earlier completed blocks can become candidates. Future summaries
    # are never included in any query's score, even during a batched forward.
    kb = k[:, :, sink:sink + full * block].reshape(batch, heads, full, block, dim)
    vb = v[:, :, sink:sink + full * block].reshape(batch, heads, full, block, dim)
    km, vm = kb.mean(-2), vb.mean(-2)
    outputs: list[Tensor] = []

    def hot_attention(start: int, end: int, indices: Tensor) -> tuple[Tensor, Tensor]:
        query = q[:, :, start:end]
        keys = k.index_select(2, indices)
        values = v.index_select(2, indices)
        positions = torch.arange(start, end, device=q.device)
        scores = query @ keys.transpose(-2, -1) / scale
        scores = scores.masked_fill(indices.unsqueeze(0) > positions.unsqueeze(1), -torch.inf)
        return scores, values

    if sink:
        scores, values = hot_attention(0, sink, torch.arange(sink, device=q.device))
        outputs.append(scores.softmax(-1) @ values)

    for start in range(sink, length, block):
        end = min(start + block, length)
        old = max(0, (start - sink) // block - cfg.recent_blocks)
        recent_start = sink + old * block
        hot_ids = torch.cat((torch.arange(sink, device=q.device), torch.arange(recent_start, end, device=q.device)))
        hot_scores, hot_values = hot_attention(start, end, hot_ids)
        query = q[:, :, start:end]
        n_queries = end - start
        if old == 0:
            outputs.append(hot_scores.softmax(-1) @ hot_values)
            continue
        mean_scores = query @ km[:, :, :old].transpose(-2, -1) / scale
        count = min(cfg.retrieved_blocks, old)
        picked = torch.argsort(mean_scores.detach(), dim=-1, descending=True, stable=True)[..., :count]
        # Expand is a view: only the selected blocks are materialized by gather.
        pick_idx = picked[..., None, None].expand(batch, heads, n_queries, count, block, dim)
        ks = kb[:, :, None, :old].expand(batch, heads, n_queries, old, block, dim).gather(3, pick_idx)
        vs = vb[:, :, None, :old].expand(batch, heads, n_queries, old, block, dim).gather(3, pick_idx)
        ks = ks.reshape(batch, heads, n_queries, count * block, dim)
        vs = vs.reshape(batch, heads, n_queries, count * block, dim)
        retrieved_scores = (query.unsqueeze(-2) * ks).sum(-1) / scale
        # Retrieved blocks are excluded from the compressed contribution.
        summarized = torch.ones_like(mean_scores, dtype=torch.bool).scatter(-1, picked, False)
        summary_scores = (mean_scores + math.log(block)).masked_fill(~summarized, -torch.inf)
        weights = torch.cat((hot_scores, retrieved_scores, summary_scores), dim=-1).softmax(-1)
        n_hot = hot_scores.shape[-1]
        hot_w, retrieved_w, summary_w = weights.split((n_hot, count * block, old), dim=-1)
        output = hot_w @ hot_values + (retrieved_w.unsqueeze(-1) * vs).sum(-2)
        outputs.append(output + summary_w @ vm[:, :, :old])
    return torch.cat(outputs, dim=2)
