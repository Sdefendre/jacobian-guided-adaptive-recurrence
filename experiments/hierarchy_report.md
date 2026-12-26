# Tier 3 hierarchical attention pilot

The strongest result was lower persistent cache storage. At 4,096 tokens, 4-token blocks with 32 retrieved blocks saved 47.6% of FP32 cache bytes and recovered 160/160 planted values. One-token attention took 10.7 times as long as the dense CPU reference. Larger blocks lost recall. Keep the existing dense default.

## What changed

Choose `--attention-modes hierarchical` in the Tier 3 trainer. The original `dense` and `block_summary` modes retain learned positions. New `dense_rope`, `local_rope` and `hierarchical` modes take unrotated projections and bypass the learned position table. They keep the table allocated for initialization and state-dict compatibility. Train with the intended positional scheme.

- Evict complete blocks after the sink and recent window. The active window contains the current partial block plus `--attention-recent-blocks` previous full blocks. The formula's window parameter is one larger than this CLI value.
- Apply the low-frequency projection before averaging normalized directions, multiply by mean projected norm and quantize that vector to 4 bits. Rank by maximum dot product across each adjacent query group (`--query-group-size`, default 1), using stable chronological tie breaking. Each head keeps its own K/V. The projection is applied again after decoding.
- Pack archived K/V to 3 bits per coordinate, with per-vector affine metadata and padding to groups of eight. Use chronological compact RoPE positions for sinks, retrieved blocks and recent tokens. Frequencies follow base 10,000. No extra inverse rotation is needed because inputs are pre-RoPE.
- Carry equal-size blocks into binary roots. Keep full-precision K, V and squared-K sums per leaf to subtract retrieved blocks exactly from each root. Recover residual counts and position sums from block indices. Rotate summary queries by physical distance to each remaining centroid. Include log mass and diagonal variance correction in one softmax. The unspecified binary variance gate defaults to on for every root and can be disabled with `--no-variance-correction`.
- The number of roots is the population count of the archived block count. Archive bytes and routing work still grow with history. The reference copies tensors on eviction and sorts all routing scores. Training uses straight-through quantization, with no derivative through discrete ranking. JVPs are surrogate derivatives and finite differences can cross quantization and selection boundaries.

For incremental inference, use a fresh cache for each independent batch. Under eval and no_grad, pass only new tokens. The cache holds separate histories for each prelude layer, recurrent depth, layer and FD perturbation. Streaming supports fixed, pondernet, residual_only, jgar_fd and jgar_v2_fd. Full-sequence training also supports JVPs.

```python
model.eval()
cache = model.new_cache()  # hierarchical mode
with torch.no_grad():
    first = model(prompt_ids, cache=cache)
    following = model(next_token_ids, cache=cache)
```

## Packed cache and recall

[Raw decode results](hierarchy_decode.json). Five seeds, 32 independent attention heads per seed for the planted-key test. Each key was placed in the first half outside the sinks, with random distractors and one-hot values. The query uses the eight slowest rotary coordinates and the planted key is twice that query. Success means the last attention output's largest coordinate matches the planted value. Block hits are recorded separately because labels can repeat. Dense RoPE got 160/160 at each length. This is a synthetic attention test, independent of the trained LM. The block-size sweep was exploratory after seeing poor recall with 64-token blocks.

| Length | Block size × blocks retrieved | Cache saving | Target block found | Value correct | Decode time / dense |
|---:|---:|---:|---:|---:|---:|
| 512 | 64 × 2 | 63.2% | 95/160 | 96/160 | 10.78× |
| 512 | 16 × 8 | 71.6% | 136/160 | 136/160 | 11.51× |
| 512 | 8 × 16 | 64.2% | 155/160 | 155/160 | 12.42× |
| 512 | 4 × 32 | 45.2% | 160/160 | 160/160 | 14.10× |
| 1024 | 64 × 2 | 74.0% | 54/160 | 57/160 | 9.86× |
| 1024 | 16 × 8 | 74.5% | 115/160 | 117/160 | 11.24× |
| 1024 | 8 × 16 | 65.8% | 152/160 | 152/160 | 12.14× |
| 1024 | 4 × 32 | 46.5% | 160/160 | 160/160 | 13.85× |
| 4096 | 64 × 2 | 82.2% | 17/160 | 18/160 | 6.80× |
| 4096 | 16 × 8 | 76.8% | 79/160 | 81/160 | 8.01× |
| 4096 | 8 × 16 | 67.2% | 140/160 | 141/160 | 8.88× |
| 4096 | 4 × 32 | 47.6% | 160/160 | 160/160 | 10.71× |

Storage and latency used a separate random stream with batch 1, two heads of width 64, four sinks and one preceding full block. Retrieval budget was 128 tokens. Changing block size also changes the local window, projected coordinates, number of candidates and metadata cost. Cache bytes measure unique retained tensor storage for one attention stream including moments, descriptors, metadata, roots and hot tokens. Dense holds FP32 rotated keys and values. Peak memory, temporary buffers, model weights, allocator overhead and GPU usage were not measured. Low precision inputs are promoted to at least FP32 in the hierarchy. Savings against a half-precision dense cache may be smaller or disappear.

We primed each cache with prefix K/V, then timed 64 individual appends after 16 warmups. The dense reference stores preallocated rotated keys and values, appends one pair and evaluates one query. Ratios divide the mean time across seeds by the corresponding dense mean. At 4,096 tokens with 4-token blocks, this was 2.69 ms versus 0.25 ms per attention call. This excludes the rest of the model.

## Short training runs

[Raw training results](hierarchy_train.json). Tier 3 synthetic stream with paired seeds, jgar_v2_fd, 32 hidden units, two heads, no prelude, one recurrent layer, two executed passes, 12 optimizer steps, batch 1 and three validation batches. All runs use the same per-length initialization and batch stream within seed. The hierarchy used 64-token blocks, two retrieved blocks and variance correction. The small-block recall setting has not been trained in this sweep.

| Tokens | Seeds | Dense RoPE PPL | Hierarchy PPL | Dense RoPE train tok/s | Original block_summary train tok/s | Hierarchy train tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 5 | 122.562 | 122.562 | 27,429 | 6,928 | 5,354 |
| 1024 | 5 | 120.976 | 120.978 | 15,650 | 5,792 | 4,476 |
| 4096 | 1 | 116.37 | 116.37 | 2,397 | 3,477 | 3,891 |

Values are arithmetic means of the trainer's rounded runs. At 4,096 the hierarchy trained 1.62× as fast as the explicit dense RoPE implementation in one run. The shorter training runs were slower. No reliable quality advantage emerged. The local-only baseline also scored 116.35 at 4,096, so these short runs offer little evidence about long-range dependencies.

[Full-prompt attention timings](hierarchy_prefill.json) provide a separate check against optimized PyTorch scaled dot product attention. On five seeds at 4,096 tokens, dense SDPA averaged 24.2 ms and hierarchical attention 203.6 ms. This measures forward-only attention on two width-16 heads including position handling, with ephemeral reconstructed vectors, one warmup and median of three calls per seed. Training, prefill and incremental decoding measure different workloads.

## Reproduction

Linux x86-64, AMD EPYC 9V74, PyTorch 2.16.0+cpu, one thread per process. Some runs overlapped on a shared CPU. Timing is indicative. The long training smoke uses seed 0 only to limit CPU time. The 512 and 1024 runs used seeds 0–4. No real-text or GPU claim follows from these measurements. The original pilot's peak CUDA and quality criteria remain open.

```bash
export PYTHONPATH=code OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q code/tests
for suite in train decode prefill; do
  python code/scripts/benchmark_hierarchy.py "/tmp/hierarchy_${suite}.json" --suite "$suite"
done
```
