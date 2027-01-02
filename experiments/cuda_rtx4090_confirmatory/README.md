# NVIDIA CUDA (RTX 4090) Pre-Registered Confirmatory Study

- **Contributor:** Junhao Chen (`@yisuanwang`), SIGS, Tsinghua University
- **Pre-registration:** [`PREREG.md`](PREREG.md) (committed at `b3d354f` before running any confirmatory seed or CUDA systems sweep)
- **Full auto-generated statistical & systems tables:** [`RESULTS.md`](RESULTS.md)
- **Hardware & Software:** Single `NVIDIA GeForce RTX 4090 (48 GB, CUDA)` (`44.39 GiB` PyTorch reported, compute capability `8.9`, 128 SMs), CUDA `13.2`, cuDNN `92801`, PyTorch `2.16.0+cu132`, Python `3.11.18`, Linux `x86_64`, zero edits to `code/jgar/` (pinned core/LM/probe modules and Track E blob hashes intact).

---

## Executive Summary & Scientific Interpretation

### Study 1 — Tier 1 `pointer_chase` ($N=8$, 90 Epochs, v0.2 `gated`, $n=15$ Fresh Seeds `15–29`)

Prior Tier 1 Round 4 (PR #8, M4 CPU, seeds `0–14`) evaluated only v0.1 (`concat`) JGAR and returned an underpowered null (`-6.8 ± 13.9 pp`). Here we fill the missing v0.2 `gated` + $J_G$ Tier 1 entry in Table 7 (`tab:confirmatory`) across 15 strictly fresh seeds (`15–29`, 7 modes × 15 seeds = **105 CUDA training runs**, exact parameter match `42,612` across all five diagnostic/control arms, strictly compute-matched within $|\Delta\bar{T}| \le 0.081$ steps).

1. **Pre-registered primary verdicts (Holm–Bonferroni $\alpha = 0.05$ across 4 primary tests): 0 of 4 rejected (strictly NOT RESOLVED).**
   - **H1b (`jgar_v2_fd − residual_only` ID acc):** `+15.30 ± 11.65 pp` (95% bootstrap CI `[+5.28, +26.01]`, $p_t = 0.0137$, exact Wilcoxon $p_W = 0.0295$, 10/15 wins). Nominally significant on both $t$ and Wilcoxon, but **misses** the rank-1 Holm–Bonferroni cutoff $\alpha/4 = 0.0125$ by `0.0012`.
   - **H1a (`jgar_v2_fd − random_probe` ID acc):** `+14.38 ± 12.23 pp` (95% bootstrap CI `[+3.93, +25.43]`, $p_t = 0.0244$, $p_W = 0.0378$, 10/15 wins). Nominally significant, fails Holm–Bonferroni.
   - **H2a (`jgar_v2_fd − random_probe` Depth $\rho$):** `+0.028 ± 0.085` ($p_t = 0.4893$, $p_W = 0.4543$, 8/15 wins) — **null within pre-declared target margin** (`HW = 0.085 < 0.100`).
   - **H2b (`jgar_v2_fd − residual_only` Depth $\rho$):** `+0.061 ± 0.100` (`HW = 0.1003`, $p_t = 0.2103$, $p_W = 0.2524$, 11/15 wins) — **underpowered null**.
2. **Bimodal grokking structure & critical FD-vs-JVP diagnostic caveat:**
   - On `pointer_chase` at 90 epochs, seeds split sharply into grokked (`95.8%–100.0%`) vs. stalled (`41%–83%`) basins. `jgar_v2_fd` reached `91.22 ± 17.11%` ID (`12/15` grokked) versus `75.92 ± 19.70%` (`6/15`) for `residual_only` and `76.84 ± 20.50%` (`6/15`) for `random_probe` (exact paired McNemar `+6 / -0`, $p = 0.0312$; Fisher exact $p = 0.0604$). Per-depth accuracy shows the entire gap lies on multi-hop depths $k=3$ (`85.3%` vs. `63.8%`/`58.2%`) and $k=4$ (`84.6%` vs. `54.3%`/`58.4%`).
   - **However, exact-JVP `jgar_v2_dir` (which measures the identical mathematical $J_G$ quantity to `~1e-5`) did NOT replicate the `jgar_v2_fd` jump:** `jgar_v2_dir` scored `82.41 ± 19.24%` (`7/15` grokked; vs. `random_probe` `+5.57 ± 13.05 pp`, $p_t = 0.3757$; vs. `residual_only` `+6.49 ± 13.90 pp`, $p_t = 0.3336$), essentially matching v0.1 `jgar_dir` (`82.08 ± 22.04%`, `9/15` grokked; `S5 = +0.33 ± 15.29 pp`, $p_t = 0.9634$) and trailing `jgar_v2_fd` by `-8.81 ± 8.54 pp` (unadjusted $p_t = 0.0441$, $p_W = 0.0781$, McNemar `+5/-0`, $p = 0.0625$). Because `JGARConfig.dropout = 0.0`, this difference is **not** caused by dropout-mask noise (PR #38); it reflects either high-variance bimodal phase-boundary sensitivity (where `~1e-5` FD perturbations alter AdamW grokking trajectories) or modest finite-step secant smoothing.
   - **OOD generalization ($k=5..8$) is flat across all 7 modes** (`27.5%–30.5%`; `S10 = +0.48 ± 2.63 pp`, $p = 0.70$; `S11 = +0.34 ± 2.89 pp`, $p = 0.80$).
3. **Proposition 2 sensor validity confirmed on Tier 1 CUDA:** `jgar_dir` ($J_F$) saturates near the identity floor (`1.461 → 0.990`, **`1.48×`** dynamic range), whereas `jgar_v2_dir` (`1.840 → 0.427`, **`4.31×`**) and `jgar_v2_fd` (`1.688 → 0.445`, **`3.79×`**) recover ~3× broader dynamic range with strictly negative contractive Rayleigh quotients ($\rho_G^{(t)} < 0$ at every step `1..6`).
4. **Honest verdict:** Strictly **not resolved** under our pre-registered Holm–Bonferroni rule. Any claim that `jgar_v2_fd` genuinely accelerates Tier 1 grokking would require a larger pre-registered follow-up ($n \ge 30$ seeds) and an explicit $\eta_0$ ablation separating finite-step regularization from sampling variance.

### Study 2 — Track E & Systems Scaling on NVIDIA RTX 4090 CUDA

1. **Cross-Architecture Track E Replication (`L=1024`, PR #24 / Paper Table 8):**
   - Frozen Track A LM (`d=256, H=8, d_ff=1024, T=6, B=1, FP32`, seeds `1–3`, 1,620 synchronized CUDA timings, **81/81 exact state parity**): RTX 4090 CUDA is **7.9×–8.5× faster** than Apple M3 Pro MPS at `L=1024` (`no_probe`: `2.732` vs. `21.772 ms`; `direct_fd m=1`: `5.124` vs. `41.041 ms`; `direct_fd m=2`: `3.987` vs. `33.856 ms`; `exact_jvp m=1`: `13.978` vs. `110.374 ms`; `exact_jvp m=2`: `9.318` vs. `75.656 ms`).
   - Crucially, **relative latency ratios at `L=1024` agree across Metal and CUDA to within ~2%**: `direct_fd m=1` = **`1.88×` (CUDA) vs. `1.89×` (MPS)**; `direct_fd m=2` = **`1.46×` vs. `1.56×`**; `exact_jvp m=1` = **`5.12×` vs. `5.07×`**; `exact_jvp m=2` = **`3.41×` vs. `3.47×`**.
2. **CUDA Peak VRAM Overhead (Deterministic Hardware Finding):**
   - At `L=1024`, `exact_jvp` (`torch.func.jvp`) nearly **doubles** peak allocated VRAM (`94.17 → 184.26 MiB`, **`+90.09 MiB / +95.7%`**; activation delta `83.00 → 173.09 MiB`, **`+108.5%`**) because dual primal+tangent tensors duplicate intermediate attention/FFN activations.
   - `direct_g_fd` adds only **`+2.03 MiB` (`+2.2%` total / `+2.4%` activation VRAM)** (`94.17 → 96.20 MiB`), reusing standard `no_grad()` forward passes.
3. **Empirical Correction to Eq. (12) Break-Even on Eager CUDA:**
   - On low-contention cells (`D=256 T=4,8`; `D=512 T=4,16`), `direct_g_fd` closely matches Eq. (12)'s `c_probe ≈ 1.0–1.5` algebra ($\hat{c}_{\text{probe}} \in [1.15, 1.57]$, empirical break-even $\bar{T}/T_{\max} \in [0.39, 0.46]$ at $m=1$, $[0.55, 0.63]$ at $m=2$, $[0.70, 0.78]$ at $m=4$ vs. Eq. (12)'s `0.40 / 0.57 / 0.73`).
   - Eager `torch.func.jvp` violates the `c_jvp ≈ 1.5` assumption on CUDA ($\hat{c}_{\text{probe}} \in [4.85, 8.02]$ at `D ∈ {256, 512}`, and `>20` in launch-bound `D ∈ {64, 128}`), collapsing empirical $m=1$ break-even to `0.03–0.17`.
4. **CUDA FP32 Cancellation Wall & Table 2 Exact-Jacobian $\mathcal{O}(D^2)$ Wall:**
   - Across `D ∈ {64..512}, T ∈ {4..16}`, `direct_g_fd` stays at `2.7e-5 – 5.1e-5` median error (`max ≤ 6.7e-5`) vs. `exact_jvp`, while `naive_f_fd` degrades up to **105× higher median / 255× higher max error** at `D=512, T=16` (`4.18e-3 / 1.47e-2` vs. `3.98e-5 / 5.76e-5`). On Track E (`L=256..1024`, 26,880 token-steps), `direct_fd` achieves `7.1e-5 – 1.14e-4` median error (`max ≤ 7.03e-4`), slightly tighter than M3 Pro MPS (`1.65e-4` median).
   - Full materialized Jacobian (`torch.func.jacrev(..., chunk_size=128)`, `B=1, L=16`): scales quadratically in peak VRAM (`15.40 → 33.94 → 133.50 → 529.48 MiB` across `D=64..512`) and reaches `46.27 ms` at `D=512` (**`25.55×`** `exact_jvp`, **`121.20×`** `direct_g_fd`), while agreeing with `exact_jvp` to exact `0.00e+00` float32 error and `direct_g_fd` to `2.15e-6 – 6.35e-6`.

---

## Shared-GPU Contention & Methodological Caveats

Following the reporting standards of PR #24 (`experiments/track_e_m3_sweep/RESULTS.md`), we document host conditions transparently:
- **Shared host GPU:** All CUDA runs executed on a single RTX 4090 that concurrently hosted another compute workload (~90–99% GPU utilization during the sweep). No exclusive-GPU isolation was available.
- **Impact on Study 2 sub-millisecond latencies:** Concurrent scheduling introduced discrete `~2.5 ms` CUDA kernel-preemption quanta in several sub-millisecond cells (notably `D=64/128, T=8`, `D=256, T=16`, and `Study 2B L=256/512` where `residual_only` shows `-13%` to `-29%` relative median jitter). Larger compute cells (`L=1024`, `D=256 T=4,8`, `D=512 T=4,16`) and **all deterministic metrics** (`torch.cuda.max_memory_allocated` VRAM, FP32 numerical errors, `jacrev` VRAM scaling, and 81/81 state parity checks) are unaffected by host load. We retained the single pre-registered capture (`96151ba`, `git_dirty: false`) without selective reruns.
- **Study 1 concurrent sharding:** To stay well under 4 GB VRAM while completing all 105 training runs in 42 minutes wall time, Study 1 ran as 5 parallel 3-seed shards (`15–17`, `18–20`, `21–23`, `24–26`, `27–29`, ~`556 MiB` driver memory each) on the same GPU. All accuracy, halting-step, Spearman $\rho$, trajectory, and per-process `max_memory_allocated` metrics are deterministic per `(mode, seed)` and unaffected; per-seed `train_seconds` in `RESULTS.md` reflects 5-way concurrent shared-GPU wall time.

---

## Reproduction Commands

```bash
# 1. Pure-Python unit test suite (CI check, no PyTorch required)
PYTHONPATH=code python3 -m unittest discover -s code/tests -v

# 2. Focused PyTorch CUDA/CPU confirmatory tests
PYTHONPATH=code pytest code/tests/test_cuda_confirmatory.py -v

# 3. Study 1: Tier 1 pointer_chase v0.2 gated (15 fresh seeds, 105 CUDA runs)
PYTHONPATH=code python3 code/scripts/train_tier1.py \
  --task pointer_chase \
  --modes fixed,pondernet,residual_only,random_probe,jgar_dir,jgar_v2_dir,jgar_v2_fd \
  --controller-type gated --epochs 90 --train-size 3500 --eval-size 600 \
  --batch-size 64 --lr 3e-3 --d-model 64 --n-heads 4 --max-steps 6 --ood-max-steps 10 \
  --kl-beta 0.05 --prior-lambda 0.35 --device cuda \
  --seeds 15,16,17,18,19,20,21,22,23,24,25,26,27,28,29 \
  --output-json experiments/cuda_rtx4090_confirmatory/tier1_pointer_chase_v2_cuda_15seed.json

# 4. Study 2: CUDA D x T scaling, exact Jacobian wall, and Track E (L=256, 512, 1024)
PYTHONPATH=code python3 code/scripts/run_cuda_systems_bench.py \
  --device cuda --out experiments/cuda_rtx4090_confirmatory/systems

# 5. Pure-Python statistical analysis & report regeneration (exact match to RESULTS.md)
PYTHONPATH=code python3 code/scripts/analyze_cuda_confirmatory.py \
  --tier1-json experiments/cuda_rtx4090_confirmatory/tier1_pointer_chase_v2_cuda_15seed.json \
  --systems-json experiments/cuda_rtx4090_confirmatory/systems/systems_summary.json \
  --out-md experiments/cuda_rtx4090_confirmatory/RESULTS.md \
  --out-tests-json experiments/cuda_rtx4090_confirmatory/tier1_paired_tests.json \
  --out-mode-csv experiments/cuda_rtx4090_confirmatory/tier1_mode_summary.csv

# 6. Verify artifact integrity
(cd experiments/cuda_rtx4090_confirmatory && sha256sum -c SHA256SUMS)
```

---

## Artifact Inventory

- `PREREG.md` — Pre-registration committed at `b3d354f` before all runs.
- `RESULTS.md` — Auto-generated full statistical and systems tables.
- `tier1_pointer_chase_v2_cuda_15seed.json` & `.meta.json` — Raw 105-run Tier 1 results, per-epoch logs, per-depth breakdowns, and step trajectories.
- `tier1_paired_tests.json` & `tier1_mode_summary.csv` — Exact paired Student-$t$, 10k bootstrap CI, exact Wilcoxon signed-rank, and Holm–Bonferroni outputs.
- `systems/` — Complete Study 2A (`D × T` summary/errors/raw timings + `exact_jacobian` wall) and Study 2B (Track E CUDA summary/per-seed summary/errors/raw timings/parity integrity + `systems_summary.json`).
- `SHA256SUMS` — SHA-256 checksums for all committed data and report files.
