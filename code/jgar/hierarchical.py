"""Block-aligned causal attention on pre-RoPE tensors (batch, heads, time, dim).

The ephemeral training path uses straight-through reconstructed vectors.
The incremental inference path stores real packed codes and affine metadata.
Both use the same routing, moment subtraction and normalization.
"""

import math
from typing import NamedTuple

import torch

from .block_attention import BlockAttentionConfig


def frequencies(x):
    d = x.size(-1)
    if d % 2:
        raise ValueError("rotary attention needs even head dimension")
    return 10000.0 ** (-torch.arange(0, d, 2, device=x.device, dtype=x.dtype) / d)


def rotate(x, positions, theta):
    phase = positions[..., None] * theta
    a, b = x[..., ::2], x[..., 1::2]
    c, s = phase.cos(), phase.sin()
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


def rope_reference(q, k, v, cfg, local=False):
    theta = frequencies(q)
    p = torch.arange(q.size(-2), device=q.device)
    scores = rotate(q, p, theta) @ rotate(k, p, theta).transpose(-2, -1)
    mask = p > p[:, None]
    if local:
        first = ((p - cfg.sink_tokens) // cfg.block_size - cfg.recent_blocks).clamp_min(0)
        mask = mask | (
            (p >= cfg.sink_tokens) & (p < (cfg.sink_tokens + first * cfg.block_size)[:, None])
        )
    return (scores / math.sqrt(q.size(-1))).masked_fill(mask, -torch.inf).softmax(-1) @ v


def encode(x, bits, packed):
    """Per-vector affine quantization. Last axis is padded to whole code groups."""
    lo, hi = torch.aminmax(x.detach(), dim=-1, keepdim=True)
    step = (hi - lo) / ((1 << bits) - 1)
    code = ((x.detach() - lo) / torch.where(step > 0, step, 1.0) + 0.5).floor()
    code = code.clamp(0, (1 << bits) - 1)
    if not packed:
        return (lo + step * code + (x - x.detach()),)
    n = 8 if bits == 3 else 2
    padded = torch.nn.functional.pad(code.to(torch.int32), (0, -x.size(-1) % n))
    shifts = torch.arange(n, device=x.device, dtype=torch.int32) * bits
    words = (padded.unflatten(-1, (-1, n)) << shifts).sum(-1, dtype=torch.int32)
    offsets = torch.arange(n * bits // 8, device=x.device, dtype=torch.int32) * 8
    data = (words[..., None] >> offsets).to(torch.uint8).flatten(-2)
    return data, lo, step


def decode(parts, bits, d):
    if len(parts) == 1:
        return parts[0]
    data, lo, step = parts
    n = 8 if bits == 3 else 2
    width = n * bits // 8
    offsets = torch.arange(width, device=data.device, dtype=torch.int32) * 8
    words = (data.int().unflatten(-1, (-1, width)) << offsets).sum(-1, dtype=torch.int32)
    shifts = torch.arange(n, device=data.device, dtype=torch.int32) * bits
    code = ((words[..., None] >> shifts) & ((1 << bits) - 1)).flatten(-2)
    return lo + step * code[..., :d]


class Node(NamedTuple):
    start: int
    size: int
    sums: torch.Tensor


def _select(x, ids):
    # Batch and head indices are independent. Avoid expanding the entire archive.
    b, h = ids.shape[:2]
    return x[
        torch.arange(b, device=x.device)[:, None, None, None],
        torch.arange(h, device=x.device)[None, :, None, None],
        ids,
    ]


class HierarchicalCache:
    """One stream per layer, recurrent pass and probe. Inputs are unrotated.

    Call append under no_grad for decoding. Discard this object at sequence end.
    Only the active window and sinks retain original token-level K/V.
    """

    def __init__(self, cfg: BlockAttentionConfig, *, packed=True):
        self.cfg = cfg
        self.packed = packed
        self.length = 0
        self.hot = None
        self.archive = None
        self.nodes = []

    def storage_bytes(self):
        """Live tensor storage, counting shared views once. Excludes scratch and Python."""
        tensors = list(self.hot or ()) + list(self.archive or ()) + [n.sums for n in self.nodes]
        stores = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in tensors}
        return sum(stores.values())

    def _evict(self, theta):
        cfg = self.cfg
        s, b = cfg.sink_tokens, cfg.block_size
        k, v = [x[:, :, s : s + b] for x in self.hot]
        self.hot = tuple(torch.cat((x[:, :, :s], x[:, :, s + b :]), 2) for x in self.hot)
        new = self._compress(k.unsqueeze(2), v.unsqueeze(2), theta)
        start = 0 if self.archive is None else self.archive[0].size(2)
        self._push(start, new[0].squeeze(2))
        self.archive = (
            new
            if self.archive is None
            else tuple(torch.cat((a, z), 2) for a, z in zip(self.archive, new))
        )

    def _compress(self, k, v, theta):
        b = self.cfg.block_size
        project = (theta * (b - 1) < math.pi / 2).repeat_interleave(2)
        u = k.detach() * project
        norm = u.norm(dim=-1, keepdim=True)
        descriptor = norm.mean(-2) * (u / norm.clamp_min(torch.finfo(u.dtype).tiny)).mean(-2)
        moments = torch.cat((k.sum(-2), v.sum(-2), k.square().sum(-2)), -1)
        return (
            moments,
            *encode(descriptor, 4, self.packed),
            *encode(k, 3, self.packed),
            *encode(v, 3, self.packed),
        )

    def _push(self, start, moments):
        node = Node(start, 1, moments)
        while self.nodes and self.nodes[-1].size == node.size:
            prev = self.nodes.pop()
            node = Node(prev.start, 2 * node.size, prev.sums + node.sums)
        self.nodes.append(node)

    @torch.no_grad()
    def prime(self, k, v):
        """Bulk load existing prefix K/V without evaluating prefix queries."""
        if self.length or not self.packed:
            raise ValueError("prime requires an empty packed cache")
        if k.ndim != 4 or k.shape != v.shape or not k.size(2):
            raise ValueError("expected matching nonempty prefix K/V")
        if k.dtype in (torch.float16, torch.bfloat16):
            k, v = k.float(), v.float()
        theta = frequencies(k)
        length = k.size(2)
        s, b = self.cfg.sink_tokens, self.cfg.block_size
        old = max(0, (length - 1 - s) // b - self.cfg.recent_blocks)
        stop = s + old * b
        if old:
            blocks = [x[:, :, s:stop].unflatten(2, (old, b)) for x in (k, v)]
            self.archive = self._compress(*blocks, theta)
            for i, moments in enumerate(self.archive[0].unbind(2)):
                self._push(i, moments)
        self.hot = tuple(torch.cat((x[:, :, :s], x[:, :, stop:]), 2) for x in (k, v))
        self.length = length

    def _retrieve(self, q, theta):
        b, d = self.cfg.block_size, q.size(-1)
        n = 3 if self.packed else 1
        old = self.archive[0].size(2)
        count = min(old, self.cfg.retrieved_blocks)
        if count == 0:
            return q.new_empty((*q.shape[:-1], 0), dtype=torch.long)
        desc = decode(self.archive[1 : 1 + n], 4, d)
        desc = desc * (theta * (b - 1) < math.pi / 2).repeat_interleave(2)
        group = self.cfg.query_group_size
        queries = q.detach().unflatten(1, (-1, group))
        keys = desc.unflatten(1, (-1, group))
        scores = (queries.unsqueeze(2) @ keys.unsqueeze(3).transpose(-1, -2)).amax(3).flatten(1, 2)
        return scores.argsort(dim=-1, descending=True, stable=True)[..., :count].sort(-1).values

    def _summaries(self, q, ids, positions, theta):
        """Subtract full-precision moments of the selected leaves from each root."""
        b, d = self.cfg.block_size, q.size(-1)
        selected = _select(self.archive[0], ids)
        means, times, masses = [], [], []
        for start, size, sums in self.nodes:
            inside = (ids >= start) & (ids < start + size)
            left = size - inside.sum(-1)
            total = sums.unsqueeze(2) - (selected * inside[..., None]).sum(-2)
            # Blocks have equal length. Recover position sums analytically.
            index_sum = size * (2 * start + size - 1) // 2 - (ids * inside).sum(-1)
            times.append(
                self.cfg.sink_tokens + (b - 1) / 2 + b * index_sum.to(q.dtype) / left.clamp_min(1)
            )
            means.append(total / (left.clamp_min(1) * b)[..., None])
            masses.append(left * b)
        k, v, k2 = torch.stack(means, -2).split(d, -1)
        mass = torch.stack(masses, -1).to(q.dtype)
        rel = positions[:, None] - torch.stack(times, -1)
        qr = rotate(q.unsqueeze(-2), rel, theta)
        scores = (qr * k).sum(-1) / math.sqrt(d)
        if self.cfg.variance_correction:
            scores = scores + (qr.square() * (k2 - k.square()).clamp_min(0)).sum(-1) / (2 * d)
        return scores + mass.clamp_min(1).log().masked_fill(mass == 0, -torch.inf), v

    def _attend(self, q, theta):
        s, b, d = self.cfg.sink_tokens, self.cfg.block_size, q.size(-1)
        positions = torch.arange(self.length - q.size(2), self.length, device=q.device)
        k, v = self.hot
        hot_p = torch.arange(k.size(2), device=q.device)
        ids = self._retrieve(q, theta) if self.archive is not None else None
        count = 0 if ids is None else ids.size(-1)
        compact = hot_p + (hot_p >= s) * (count * b)
        qr = rotate(q, compact[-q.size(2) :], theta)
        hot_scores = qr @ rotate(k, compact, theta).transpose(-1, -2) / math.sqrt(d)
        hot_scores = hot_scores.masked_fill(hot_p > hot_p[-q.size(2) :, None], -torch.inf)
        if ids is None:
            return hot_scores.softmax(-1) @ v
        summary_scores, summary_v = self._summaries(q, ids, positions, theta)
        scores = [hot_scores, summary_scores]
        if count:
            n = 3 if self.packed else 1

            def read(offset):
                parts = tuple(_select(x, ids) for x in self.archive[offset : offset + n])
                return decode(parts, 3, d).flatten(3, 4)

            rk, rv = read(1 + n), read(1 + 2 * n)
            rp = torch.arange(s, s + count * b, device=q.device)
            scores.append((qr.unsqueeze(-2) * rotate(rk, rp, theta)).sum(-1) / math.sqrt(d))
        weights = torch.cat(scores, -1).softmax(-1).split([x.size(-1) for x in scores], -1)
        out = weights[0] @ v + (weights[1].unsqueeze(-1) * summary_v).sum(-2)
        if count:
            out = out + (weights[2].unsqueeze(-1) * rv).sum(-2)
        return out

    def append(self, q, k, v):
        if self.packed and torch.is_grad_enabled():
            raise RuntimeError("use no_grad for a persistent inference cache")
        if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or not q.size(2):
            raise ValueError("expected matching nonempty [batch, heads, length, dim] tensors")
        if q.size(1) % self.cfg.query_group_size:
            raise ValueError("query group size must divide head count")
        # Accumulate moments and compute rotary phases at least in fp32.
        dtype = q.dtype
        if dtype in (torch.float16, torch.bfloat16):
            q, k, v = q.float(), k.float(), v.float()
        theta = frequencies(q)
        s, b = self.cfg.sink_tokens, self.cfg.block_size
        outputs = []
        i = 0
        while i < q.size(2):
            if self.length < s:
                room = s - self.length
            else:
                room = b - (self.length - s) % b
                if room == b and self.length >= s + (self.cfg.recent_blocks + 1) * b:
                    self._evict(theta)
            j = min(i + room, q.size(2))
            chunk = (k[:, :, i:j], v[:, :, i:j])
            self.hot = (
                tuple(x.clone() for x in chunk)
                if self.hot is None
                else tuple(torch.cat((a, z), 2) for a, z in zip(self.hot, chunk))
            )
            self.length += j - i
            outputs.append(self._attend(q[:, :, i:j], theta))
            i = j
        return torch.cat(outputs, 2).to(dtype)
