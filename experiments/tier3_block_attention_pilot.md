# Tier 3 pilot: retrieved blocks plus mass-weighted summaries

**Status:** exploratory reference implementation, not a reproduction or a speedup claim. The supplied equation retains exact hot tokens and selected historical blocks, then approximates other history with weighted moments. This pilot isolates the first-order idea: causal sink/recent tokens, query-specific retrieval of completed blocks ranked by mean-key dot product, and one mean-key/value summary per remaining block with log-multiplicity correction. One softmax normalizes all three contributions. The retrieval set is excluded from summaries, so no token is counted twice. The screenshot's RoPE remapping, low-bit quantization, binary hierarchy, projected/grouped query routing and diagonal variance correction are **not implemented**. JGAR currently uses learned absolute positions; no changes to Tier 1/2, weights, controller modes or default dense attention.

The reference processes query blocks instead of building a single full attention score matrix. It still retains K/V and computes scores against every older block mean, and its training autograd can retain intermediates; it is not a compressed KV-cache implementation. Discrete top-k ranking is piecewise differentiable; near selection boundaries finite differences may disagree with a local JVP. Dropout must be zero in this first implementation. Existing recurrence loops still execute every configured step; halting expectation is not realized wall-clock sparsity.

## Reproducible CPU smoke (2026-12-25)

Base commit `6003a8a5795e1c132cb92e26186866d34b4b0497`; experiment source in this PR. Linux x86-64 (AMD EPYC 9V74), PyTorch 2.7.1+cpu, one OMP/MKL thread. Dataset is existing offline synthetic stream, dataset seed 42; paired training seeds 0, 1, 2, identical parameter counts within each attention-mode pair, same batches, same loss, no dropout. All runs used the existing probe-inclusive harness. `tier3_block_attention_cpu_smoke.json` includes every run (sample heatmaps omitted to keep artifact small). No CUDA memory data or peak CPU RSS comparison was measured. Timings at these sizes are short and shared CPU noise is possible.

```bash
cd code
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/train_tier3_lm.py --dataset synthetic --modes fixed,residual_only,random_probe,jgar_fd --attention-modes dense,block_summary --attention-block-size 8 --attention-sinks 2 --attention-recent-blocks 1 --attention-retrieved-blocks 1 --seeds 0,1,2 --d-model 16 --n-heads 2 --d-ff 32 --seq-len 48 --n-prelude-layers 1 --n-recurrent-layers 1 --max-steps 2 --train-steps 20 --kl-warmup-steps 5 --batch-size 2 --max-train-tokens 4096 --max-val-tokens 1152 --device cpu --output-json /tmp/jgar-block-attn-results.json
python scripts/train_tier3_lm.py --dataset synthetic --modes jgar_fd,residual_only,random_probe --attention-modes dense,block_summary --attention-block-size 16 --attention-sinks 4 --attention-recent-blocks 1 --attention-retrieved-blocks 1 --seeds 0,1,2 --d-model 24 --n-heads 2 --d-ff 48 --seq-len 192 --n-prelude-layers 1 --n-recurrent-layers 1 --max-steps 2 --train-steps 40 --kl-warmup-steps 8 --batch-size 2 --max-train-tokens 16384 --max-val-tokens 4096 --device cpu --output-json /tmp/jgar-block-attn-long-results.json
PYTHONPATH=. python -m unittest discover -s tests -v
```

### Initial results (means of three seeds)

| Sequence | Mode | Dense PPL | Block PPL | Dense train tok/s | Block train tok/s | Dense eval tok/s | Block eval tok/s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 48 | fixed | 121.79 | 121.79 | 20,959 | 4,932 | 60,059 | 13,679 |
| 48 | residual_only | 122.12 | 122.12 | 18,231 | 5,441 | 56,993 | 11,872 |
| 48 | random_probe | 121.91 | 121.91 | 16,952 | 4,971 | 55,049 | 11,293 |
| 48 | jgar_fd | 122.12 | 122.12 | 15,613 | 4,243 | 39,099 | 8,447 |
| 192 | jgar_fd | 101.97 | 101.97 | 22,627 | 6,832 | 47,125 | 12,739 |
| 192 | residual_only | 101.97 | 101.97 | 28,748 | 7,991 | 69,718 | 20,049 |
| 192 | random_probe | 101.97 | 101.97 | 29,598 | 8,134 | 72,996 | 17,492 |

**No improvement established.** Rounded validation PPL and expected halting depth are essentially unchanged (JGAR-FD: 1.82 at L=48 and 1.81 at L=192). The unfused implementation is ~3.3–3.7× slower for JGAR-FD training and ~3.7–4.6× slower in evaluation. This short, undertrained smoke is not evidence of quality parity on long-context retrieval or trained models. No actual memory improvement measured; CUDA allocated-peak logging is available for a GPU follow-up, with the caveat that it includes persistent model/optimizer buffers and reports absolute allocated bytes within a run.

## Next prespecified experiment (not run)

Use identical model seeds, batch streams, parameters and training budget; compare dense, local-only (retrieval 0 with summaries is **not** local-only), block summaries with retrieval 0, and block retrieval with summaries (1/2/4 blocks). For actual local-only, add a separate mask baseline before the full study. Include fixed, residual-only, random-probe, JGAR-FD and JGAR-directional controls; at least five paired seeds. Test sequence lengths 256/512/1024 and a deliberately long-range associative-recall corpus where key/value targets appear beyond the local window, plus WikiText-2 or TinyStories. Track validation NLL/PPL, retrieval accuracy by target distance, expected and executed recurrence steps, probe-inclusive train and evaluation tok/s, and measured peak CUDA allocation on the same device with independent process runs and warm-up. Compare at equal accuracy and parameter count, with paired confidence intervals. Pre-register a useful improvement as at least 20% lower peak allocated memory at L>=512 with <=1% relative PPL degradation and no material retrieval-accuracy regression, and report latency tradeoffs rather than implying reduced scores guarantee savings. If no improvement, retain dense and investigate fused/chunked kernels or full hierarchical moments only after measuring the bottleneck. No GPU run or cost incurred in this CPU smoke.
