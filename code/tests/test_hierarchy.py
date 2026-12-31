"""Regression checks for binary summaries and persistent attention."""

import unittest
from importlib.util import find_spec

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from jgar.block_attention import BlockAttentionConfig
    from jgar.hierarchical import (
        HierarchicalCache,
        decode,
        encode,
        frequencies,
        rope_reference,
        rotate,
    )
    from jgar.lm import JGARLanguageModel, JGARLMConfig


@unittest.skipUnless(HAS_TORCH, "requires PyTorch")
class TestHierarchy(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(467)

    def test_pack_affine(self):
        for d in (2, 8, 12, 64):
            x = torch.randn(10, d)
            x[0] = -3
            for bits in (3, 4):
                parts = encode(x, bits, True)
                self.assertEqual(parts[0].dtype, torch.uint8)
                if d % 8 == 0:
                    self.assertEqual(parts[0].numel() * 8, x.numel() * bits)
                actual = decode(parts, bits, d)
                self.assertTrue(((actual - x).abs() <= parts[-1] / 2 + 1e-6).all())
                torch.testing.assert_close(actual, decode(encode(x, bits, False), bits, d))

    def test_dense_when_all_hot_and_prefix(self):
        q, k, v = [torch.randn(2, 2, 37, 8) for _ in range(3)]
        cfg = BlockAttentionConfig(4, 3, 12, 0)
        with torch.no_grad():
            torch.testing.assert_close(
                HierarchicalCache(cfg).append(q, k, v), rope_reference(q, k, v, cfg)
            )
            for sinks in (0, 2, 37):
                for count in (0, 1, 99):
                    cfg = BlockAttentionConfig(4, sinks, 0, count, 2)
                    full = HierarchicalCache(cfg, packed=False).append(q, k, v)
                    stream = HierarchicalCache(cfg)
                    pieces = [stream.append(*xyz) for xyz in zip(*(x.split(5, 2) for x in (q, k, v)))]
                    torch.testing.assert_close(torch.cat(pieces, 2), full)
                    self.assertEqual(
                        len(stream.nodes), ((36 - sinks) // 4 if sinks < 37 else 0).bit_count()
                    )

    def test_subtraction_variance_and_compact_positions(self):
        # At t=9, old blocks [1,3), [3,5), [5,7), [7,9) form one root.
        # Force retrieval of nonadjacent blocks 0 and 2. Compare directly with
        # the unselected tokens, without using cached moments or position sums.
        q, k, v = [torch.randn(1, 1, 10, 8, dtype=torch.float64) for _ in range(3)]
        for enabled in (False, True):
            cfg = BlockAttentionConfig(2, 1, 0, 2, variance_correction=enabled)
            cache = HierarchicalCache(cfg)
            cache._retrieve = lambda x, theta, cache=cache: (
                torch.tensor([0, 2]).expand(*x.shape[:-1], 2)
                if cache.archive[0].size(2) >= 4
                else torch.empty((*x.shape[:-1], 0), dtype=torch.long)
            )
            with torch.no_grad():
                actual = cache.append(q, k, v)[0, 0, -1]
            theta = frequencies(q)
            qr = rotate(q[0, 0, -1], torch.tensor(5), theta)

            def compact(x):
                middle = encode(x[0, 0, [1, 2, 5, 6]], 3, False)[0]
                return torch.cat((x[0, 0, :1], middle, x[0, 0, -1:]))

            logits = rotate(compact(k), torch.arange(6), theta) @ qr / 8**0.5
            old = [3, 4, 7, 8]
            rest = k[0, 0, old]
            relative = rotate(q[0, 0, -1], torch.tensor(9 - 5.5), theta)
            summary = (relative @ rest.mean(0)) / 8**0.5 + torch.tensor(4.0, dtype=q.dtype).log()
            if enabled:
                summary += (relative.square() @ rest.var(0, unbiased=False)) / 16
            values = torch.cat((compact(v), v[0, 0, old].mean(0, keepdim=True)))
            expected = torch.cat((logits, summary.reshape(1))).softmax(0) @ values
            torch.testing.assert_close(actual, expected)

    def test_group_routing_and_projection(self):
        # A large high-frequency component should be projected away at B=4.
        k = torch.zeros(1, 2, 9, 8)
        k[:, :, 0:4, 0] = 100
        k[:, :, 0:4, 6] = 1
        k[:, :, 4:8, 7] = 1
        q = torch.zeros_like(k)
        q[..., 0] = 100
        q[:, 0, :, 6] = 1
        q[:, 1, :, 7] = 2
        with torch.no_grad():
            for group, expected in [(1, [0, 1]), (2, [1, 1])]:
                cache = HierarchicalCache(BlockAttentionConfig(4, 0, 0, 1, group))
                cache.append(q, k, k)
                self.assertEqual(
                    cache._retrieve(q[:, :, -1:], frequencies(q)).flatten().tolist(), expected
                )

    def test_cache_size_gradient_and_jvp(self):
        q, k, v = [torch.randn(1, 2, 257, 16) for _ in range(3)]
        cfg = BlockAttentionConfig(16, 2, 1, 2)
        with torch.no_grad():
            cache = HierarchicalCache(cfg)
            cache.append(q, k, v)
            self.assertLess(cache.storage_bytes(), k.nbytes + v.nbytes)

        def fn(x):
            return HierarchicalCache(cfg, packed=False).append(x, x, x)

        q.requires_grad_()
        result, tangent = torch.func.jvp(fn, (q,), (v,))
        self.assertTrue(tangent.isfinite().all())
        result.sum().backward()
        self.assertTrue(q.grad.isfinite().all())

    def test_prime_matches_streaming_across_boundaries(self):
        cfg = BlockAttentionConfig(4, 3, 1, 2)
        q, k, v = [torch.randn(2, 2, 44, 12) for _ in range(3)]
        with torch.no_grad():
            full = HierarchicalCache(cfg).append(q, k, v)
            for prefix in (1, 3, 4, 11, 12, 24, 43):
                cache = HierarchicalCache(cfg)
                cache.prime(k[:, :, :prefix], v[:, :, :prefix])
                result = cache.append(q[:, :, prefix:], k[:, :, prefix:], v[:, :, prefix:])
                torch.testing.assert_close(result, full[:, :, prefix:])
                self.assertEqual(cache.length, 44)

    def test_local_only_mask_and_guardrails(self):
        cfg = BlockAttentionConfig(4, 1, 0, 0)
        x = torch.zeros(1, 1, 10, 4)
        v = x.clone()
        v[:, :, 2] = 1
        local = rope_reference(x, x, v, cfg, local=True)
        self.assertEqual(local[0, 0, -1, 0].item(), 0)
        with torch.no_grad():
            result = HierarchicalCache(cfg).append(x, x, v)
            torch.testing.assert_close(result, rope_reference(x, x, v, cfg))
            with self.assertRaises(ValueError):
                HierarchicalCache(cfg).append(*[x[..., :3]] * 3)
        with self.assertRaises(RuntimeError):
            HierarchicalCache(cfg).append(x, x, v)

    def test_model_cache_across_depth_and_probes(self):
        tokens = torch.randint(32, (2, 31))
        with torch.no_grad():
            for mode in ("fixed", "jgar_fd", "jgar_v2_fd"):
                cfg = JGARLMConfig(
                    vocab_size=32,
                    d_model=16,
                    n_heads=2,
                    d_ff=32,
                    n_recurrent_layers=2,
                    max_steps=3,
                    mode=mode,
                    attention_mode="hierarchical",
                    block_attention=BlockAttentionConfig(4, 1, 0, 1),
                )
                model = JGARLanguageModel(cfg).eval()
                cache = model.new_cache()
                full = model(tokens)
                chunks = [model(x, cache=cache) for x in tokens.split(6, 1)]
                for field in ("final_logits", "expected_steps"):
                    joined = torch.cat([getattr(x, field) for x in chunks], dim=1)
                    torch.testing.assert_close(joined, getattr(full, field), atol=2e-5, rtol=2e-5)
                self.assertEqual(cache["length"], 31)
                self.assertEqual(cache["probe"][0][0].length, 0 if mode == "fixed" else 31)
