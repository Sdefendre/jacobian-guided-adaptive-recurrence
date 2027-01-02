# Pre-Registration: NVIDIA CUDA (RTX 4090) Confirmatory Study — Tier 1 v0.2 $J_G$ ($n=15$ Fresh Seeds) & Track E Systems Scaling

This pre-registration was written and committed **before** running any confirmatory Tier 1 seed (`15–29`) or any CUDA systems benchmark sweep. Hypotheses, sample size, control arms, statistical tests, and decision rules are fixed below and will not be altered after observing outcomes.

- **Contributor:** Junhao Chen (`@yisuanwang`), SIGS, Tsinghua University
- **Hardware Target:** Single NVIDIA GeForce RTX 4090 (48 GB, CUDA)
- **Code Base:** `Sdefendre/jacobian-guided-adaptive-recurrence` (`main` at `5a1b7c3`), zero edits to `code/jgar/` (leaving all pinned core/LM/probe modules and Track E blob hashes unchanged).

---

## Motivation & Gap in Existing Evidence

Prior empirical studies in this repository were executed exclusively on Apple Silicon (M4 Pro / M3 Pro CPU and Metal MPS):
1. **Tier 1 `pointer_chase` Round 4 (PR #8, M4 CPU, seeds `0–14`):** Evaluated only **v0.1** JGAR probes ($\kappa_F$, $\hat{\nu}_F$) with the `concat` halting controller and returned an underpowered null (`-6.8 ± 13.9 pp` ID, `-0.090 ± 0.140` $\rho$). Whether the **v0.2 residual-operator probes** ($J_G = J_F - I$: zero-cancellation direct-$G$ FD `jgar_v2_fd` and exact JVP `jgar_v2_dir`) paired with the **v0.2 `gated` dual-branch controller** resolve Tier 1 `pointer_chase` at the validated 90-epoch budget on fresh out-of-sample seeds has never been tested.
2. **Track E Systems & FLOP Break-Even (PR #24, M3 Pro CPU/MPS):** Measured fixed-depth sensitivity latency only on Apple Silicon (`d=256`, `L ∈ {256, 512, 1024}`). NVIDIA CUDA exhibits distinct kernel-launch, autodiff (`torch.func.jvp`), and memory-hierarchy behavior; empirical CUDA peak VRAM (`torch.cuda.max_memory_allocated`), latency across hidden dimensions $D \in \{64, 128, 256, 512\}$ and depths $T \in \{4, 8, 16\}$, full materialized Jacobian scaling (`torch.func.jacrev`), and direct Track E `L ∈ {256, 512, 1024}` replication on CUDA are missing for v1.0.

---

## Study 1: Tier 1 `pointer_chase` ($N=8$, `pool="last"`) v0.2 `gated` Confirmatory Study on CUDA

### Seeds & Zero-Reuse Rule
- **Strictly fresh seeds:** `15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29` (**$n = 15$**).
- Zero reuse of Round 4 seeds `0–14`. Fixed $n = 15$ with no optional stopping or post-hoc hyperparameter changes.

### Arms (7 Modes × 15 Seeds = 105 CUDA Training Runs)
All runs share identical Round 4 task/optimization settings: `pointer_chase` ($N=8$, ID hops `1–4`, OOD hops `5–8`), `train_size=3500`, `eval_size=600`, `batch_size=64`, `lr=3e-3`, `d_model=64`, `n_heads=4`, `d_ff=128`, `max_steps=6`, `ood_max_steps=10`, `kl_beta=0.05`, `prior_lambda=0.35`, `epochs=90`, `task_loss="halt"`, no KL warmup, `pool="last"`, `device="cuda"`.

1. `fixed`: Weight-tied fixed-depth $T=6$ baseline.
2. `pondernet`: State-only learned halting gate (ACT/PonderNet control).
3. `residual_only` (`controller_type="gated"`): Mandatory control #1 — state $h^{(t)}$ + progress $\delta^{(t)}$ only, exact parameter match with JGAR arms.
4. `random_probe` (`controller_type="gated"`): Mandatory control #2 — matched-scale Gaussian noise in place of Jacobian scalars, exact parameter match.
5. `jgar_dir` (`controller_type="gated"`): v0.1 $J_F$ exact 1-JVP directional contraction $\kappa_F^{(t)}$ (tests Proposition 2 residual-identity saturation vs. $J_G$ on Tier 1).
6. `jgar_v2_dir` (`controller_type="gated"`): v0.2 $J_G = J_F - I$ exact 1-JVP $(\kappa_G^{(t)}, \rho_G^{(t)})$.
7. `jgar_v2_fd` (`controller_type="gated"`): v0.2 $J_G$ zero-cancellation direct-$G$ FD $(\kappa_G^{(t)}, \rho_G^{(t)})$.

### Primary Pre-Registered Hypotheses (Holm–Bonferroni $\alpha = 0.05$ Across 4 Primary Tests)
- **H1a:** `jgar_v2_fd − random_probe` ID accuracy $> 0$ (target margin $\Delta = 5.0\text{ pp}$).
- **H1b:** `jgar_v2_fd − residual_only` ID accuracy $> 0$ (target margin $\Delta = 5.0\text{ pp}$).
- **H2a:** `jgar_v2_fd − random_probe` ID depth Spearman $\rho(\mathbb{E}[T], d^*) > 0$ (target margin $\Delta = 0.100$).
- **H2b:** `jgar_v2_fd − residual_only` ID depth Spearman $\rho(\mathbb{E}[T], d^*) > 0$ (target margin $\Delta = 0.100$).

### Decision Rule & Statistical Reporting
For every paired comparison across $n=15$ seeds (identical data splits and initialization per seed):
- Report mean, sample SD, **95% Student-$t$ CI** ($\text{df}=14$, $t_{0.975,14}=2.1448$), **95% bootstrap percentile CI** ($10{,}000$ resamples, fixed seed `2026`), two-sided paired Student-$t$ $p$-value, **Wilcoxon signed-rank two-sided $p$-value**, Holm–Bonferroni familywise decision, and seed win count.
- **Supported:** 95% Student-$t$ CI strictly excludes zero in the predicted direction AND passes Holm–Bonferroni ($\alpha=0.05$).
- **Contradicted:** 95% Student-$t$ CI strictly excludes zero in the opposite direction.
- **Not resolved:** 95% Student-$t$ CI includes zero; explicitly labelled **underpowered null** if achieved 95% half-width exceeds the pre-declared target $\Delta$, or **null within target margin** otherwise.
- **Compute-match audit:** Flag any pair with $|\Delta\mathbb{E}[T]| > 0.25$ steps as not compute-matched in steps.

### Secondary & Diagnostic Audits (Explicitly Labelled Secondary)
- `jgar_v2_dir` vs. `random_probe`, `residual_only`, and `jgar_dir` (exact JVP vs. FD and v0.2 $J_G$ vs. v0.1 $J_F$).
- `jgar_v2_fd` vs. `pondernet` and `fixed`.
- Per-depth ID accuracy ($k=1..4$), OOD accuracy ($k=5..8$), grokking rate ($\text{ID} \ge 85\%$), step-wise $(\kappa_G, \rho_G, \kappa_F, \delta)$ dynamic range, synchronized CUDA wall-clock seconds/seed, and peak allocated CUDA memory (`torch.cuda.max_memory_allocated`).

---

## Study 2: Track E — NVIDIA RTX 4090 CUDA Systems & Break-Even Scaling

### Sweep 2A: Hidden Dimension $D$ × Recurrence Depth $T$ Scaling & Exact Jacobian Wall
- Grid: $D \in \{64, 128, 256, 512\}$ (`n_heads = 4` for $D \in \{64, 128\}$, `n_heads = 8` for $D \in \{256, 512\}$, `d_ff = 4 * D`), recurrence depth $T \in \{4, 8, 16\}$, batch size $B = 8$, sequence length $L = 64$, frozen random FP32 `RecurrentTransformerBlock`.
- Methods (counterbalanced cyclic Latin-square order, 5 warmup + 20 timed rounds per `(D, T)` cell):
  - `no_probe` ($m=0$), `residual_only` ($m=1$), `random_probe` ($m=1$)
  - `direct_g_fd` at cadences $m \in \{1, 2, 4\}$
  - `naive_f_fd` at cadence $m = 1$ (testing `fp32` cancellation behavior on CUDA)
  - `exact_jvp` (`torch.func.jvp`) at cadences $m \in \{1, 2, 4\}$
- **Full Materialized Jacobian Benchmark (`exact_jacobian`, `torch.func.jacrev`):** Measured separately on single-step single-example state ($B=1$, $L=16$, $D \in \{64, 128, 256, 512\}$, state dim $N = L \cdot D \in \{1024, 2048, 4096, 8192\}$) against `exact_jvp` and `direct_g_fd` to empirically verify Table 1's $\mathcal{O}(D^2)$ memory/latency wall and exact numerical agreement (`|kappa_exact_jac - kappa_jvp|`, `|kappa_direct_fd - kappa_exact_jac|`).
- Metrics: CUDA event-synchronized median & p95 latency (ms), throughput (token-steps/s), peak allocated CUDA VRAM (MiB), numerical agreement vs. exact JVP, empirical overhead coefficient $\hat{c}_{\text{probe}}$, and empirical Eq. (12) break-even halting depth ratio $\bar{T}/T_{\max} < 1 / (1 + \hat{c}_{\text{probe}}/m)$.

### Sweep 2B: Direct Track E CUDA Replication of PR #24 (`L ∈ {256, 512, 1024}`)
- Exact frozen Track A causal LM architecture (`JGARLMConfig`: `vocab_size=256`, `d_model=256`, `n_heads=8`, `d_ff=1024`, `max_seq_len=1024`, `n_prelude_layers=0`, `n_recurrent_layers=1`, `max_steps=6`, `mode="fixed"`, `dropout=0.0`, FP32, batch size 1).
- Exact same seeds (`1, 2, 3`), sequence lengths (`L ∈ {256, 512, 1024}`), 9 configurations (`no_probe`, `{exact_jvp, direct_fd, residual_only, random_probe} × {m=1, m=2}`), 5 warmup + 20 timed rounds in counterbalanced cyclic Latin-square order (1,620 synchronized CUDA timings total), plus peak CUDA memory, first-round state parity (`max_delta == 0`), and all per-token numerical comparisons (`|kappa_fd - kappa_jvp|`, `|rho_fd - rho_jvp|`).
