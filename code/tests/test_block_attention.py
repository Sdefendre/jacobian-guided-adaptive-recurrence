"""Correctness gates for the unoptimized attention prototype."""
import unittest
from importlib.util import find_spec

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from jgar.block_attention import BlockAttentionConfig, block_summary_attention
    from jgar.lm import JGARLanguageModel, JGARLMConfig, compute_lm_loss


def dense(q, k, v):
    scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
    mask = torch.ones(q.shape[-2], q.shape[-2], dtype=torch.bool).triu(1)
    return scores.masked_fill(mask, -torch.inf).softmax(-1) @ v


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestBlockAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.q, self.k, self.v = [torch.randn(2, 2, 13, 4) for _ in range(3)]

    def test_all_retrieved_is_dense(self):
        for sinks in (0, 2, 13):
            cfg = BlockAttentionConfig(3, sinks, 1, 99)
            actual = block_summary_attention(self.q, self.k, self.v, cfg)
            torch.testing.assert_close(actual, dense(self.q, self.k, self.v))

    def test_identical_keys_preserve_mass(self):
        # Values vary: a missing log(block_size) would bias recent tokens.
        k = self.k[:, :, :1].expand_as(self.k)
        for retrieved in (0, 1):
            cfg = BlockAttentionConfig(3, 2, 0, retrieved)
            torch.testing.assert_close(block_summary_attention(self.q, k, self.v, cfg), dense(self.q, k, self.v))

    def test_retrieval_and_summary_share_one_denominator(self):
        q = torch.ones(1, 1, 5, 1)
        k = torch.tensor([0., 2., 4., 6., 0.]).view_as(q)
        v = torch.tensor([1., 3., 10., 20., 5.]).view_as(q)
        actual = block_summary_attention(q, k, v, BlockAttentionConfig(2, 0, 0, 1))
        # At t=4, second block is retrieved; first contributes mean K=1,
        # mean V=2 with multiplicity two, and the current token is exact.
        scores = torch.tensor([1. + torch.log(torch.tensor(2.)), 4., 6., 0.])
        expected = (scores.softmax(0) * torch.tensor([2., 10., 20., 5.])).sum()
        torch.testing.assert_close(actual[0, 0, 4, 0], expected)

    def test_prefix_causality_and_finite_jvp(self):
        cfg = BlockAttentionConfig(3, 1, 0, 1)
        def fn(q, k, v):
            return block_summary_attention(q, k, v, cfg)
        args = (self.q, self.k, self.v)
        result, tangent = torch.func.jvp(fn, args, tuple(torch.ones_like(x) for x in args))
        self.assertTrue(torch.isfinite(tangent).all())
        perturbed = tuple(torch.cat((x[:, :, :8], x[:, :, 8:] + 20), dim=2) for x in args)
        torch.testing.assert_close(result[:, :, :8], fn(*perturbed)[:, :, :8])

    def test_model_backward_and_causality(self):
        tokens = torch.randint(0, 16, (2, 13))
        for mode in ("fixed", "residual_only", "random_probe", "jgar_fd", "jgar_dir"):
            cfg = JGARLMConfig(vocab_size=16, d_model=16, n_heads=2, d_ff=32,
                max_seq_len=13, n_recurrent_layers=1, max_steps=2, mode=mode,
                attention_mode="block_summary", block_attention=BlockAttentionConfig(3, 1, 0, 1))
            model = JGARLanguageModel(cfg)
            torch.manual_seed(51)
            result = model(tokens)
            loss = compute_lm_loss(result, tokens, cfg)["loss"]
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            other = tokens.clone(); other[:, 8:] = (other[:, 8:] + 1) % 16
            torch.manual_seed(51)
            changed = model(other)
            torch.testing.assert_close(result.final_logits[:, :8], changed.final_logits[:, :8], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(result.expected_steps[:, :8], changed.expected_steps[:, :8], atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
