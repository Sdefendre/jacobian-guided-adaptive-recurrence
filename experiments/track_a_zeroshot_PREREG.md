# Track A Pre-Registration: Zero-Shot Test-Time Stopping (No Learned Halting Gate)

- **Date locked:** 2026-12-08 (committed to git prior to executing any confirmatory seed `1–15`).
- **Motivation:** Our v0.3 pre-registered $n=15$ confirmatory studies (Issues #10–#11) established an empirical split: Proposition 2's residual-operator sensitivity $(\kappa_G, \rho_G)$ is validated as a genuine internal-geometry sensor (Holm–Bonferroni confirmed on WikiText-2, $p=0.0094$), whereas supplying detached Jacobian scalars to learned PonderNet halting gates returns well-powered nulls. Track A removes learned halting gates, KL priors, and training-time probe overhead completely, testing whether $(\kappa_G, \rho_G)$ directly improves **zero-shot test-time early exit** on frozen anytime-trained recurrent backbones.
- **Pilot vs. Confirmatory Separation:** `seed = 0` was used strictly as a calibration pilot (saved outside `experiments/`) to verify anytime convergence, target budget zones, and MPS compatibility. **Zero confirmatory seeds (`1–15`) have been run prior to committing this document.**

---

## 1. Frozen Backbone Training & Paired Within-Checkpoint Design

For each fresh confirmatory seed $s \in \{1, 2, \dots, 15\}$ ($n = 15$), we train **one** gate-free anytime recurrent backbone via uniform all-step cross-entropy $\mathcal{L}_{\text{anytime}} = \frac{1}{T_{\max}}\sum_{t=1}^{T_{\max}} \text{CE}(z^{(t)}, y)$ (zero halting controller parameters, zero KL penalty, zero probe calls during training). Every zero-shot stopping rule is then evaluated on the **exact same frozen checkpoint and validation split** for seed $s$, eliminating training-run variance between rules and yielding exact within-checkpoint paired differences.

### Benchmark 1: Tier 2 — $7\times 7$ Grid Maze Shortest-Path Solver
- **Model:** `JGARGridMazeModel` (`d_model=128`, `n_heads=4`, `d_ff=256`, `max_steps=8`, `ood_max_steps=12`, `mode="fixed"`, uniform all-step CE).
- **Data & Budget:** `train_size=4000`, `eval_size=500`, `id_path=[2,8]`, `ood_path=[9,14]`, `epochs=25`, `batch_size=64`, `lr=2e-3` (cosine), Apple M4 Pro MPS.
- **Probe:** Zero-cancellation direct-$G$ finite-difference probe `residual_jacobian_direct_fd(..., step_size=5e-4)` (verified $<10^{-4}$ vs. exact `torch.func.jvp`).
- **Target Budget & AUC Window:** Primary target step budget $\bar{T}^* = 3.0$ (where `seed=0` pilot showed the steepest transition `76.8% → 92.2% → 94.8%`); normalized trapezoidal Pareto AUC window $\bar{T} \in [2.0, 7.0]$.

### Benchmark 2: Tier 3 — WikiText-2 Byte-Level Causal Language Model
- **Model:** Pure 1-layer-per-step weight-tied `JGARLanguageModel` (`vocab=256`, `d_model=256`, `n_heads=8`, `d_ff=1024`, `n_prelude_layers=0`, `n_recurrent_layers=1`, `max_steps=6`, `seq_len=128`, `987,905` params, uniform all-step CE). Chosen over `1+2L` after the `seed=0` pilot showed `4.8×` steeper depth progression (`9.985 → 9.421` PPL vs. `11.267 → 11.150`), providing real adaptive headroom.
- **Data & Budget:** `Salesforce/wikitext` (`wikitext-2-raw-v1`, UTF-8 bytes), `train_steps=800`, `batch_size=16`, `lr=8e-4` (cosine), `eval_batches=24` (`49,152` validation tokens/seed), Apple M4 Pro MPS.
- **Probe:** Strictly causal per-token direct-$G$ FD `residual_jacobian_direct_fd(..., step_size=5e-4, per_token=True)`.
- **Target Budget & AUC Window:** Primary target step budget $\bar{T}^* = 3.0$ (50% step reduction); normalized trapezoidal Val NLL AUC window $\bar{T} \in [2.0, 5.0]$ (linearly interpolated in additive NLL, reported in both NLL and $\exp(\text{NLL})$ PPL).

---

## 2. Candidate Zero-Shot Stopping Rules

For every item $n$ and step $t \in \{1,\dots,T_{\max}\}$, a rule halts at $T_{\text{stop}}(n;\tau) = \min(\{t : S_{n,t} \le \tau\} \cup \{T_{\max}\})$:
- **Baselines:** `fixed_step` (static uniform depth with exact randomized linear interpolation), `random_exit` (i.i.d. $\mathcal{U}(0,1)$ noise).
- **Hidden-State-Only Rules (zero readout-head projection at intermediate steps):** `delta` ($\|\Delta h^{(t)}\|_2 / \|h^{(t)}\|_2$), `max_cell_delta` (Maze), `kappa_g` ($\kappa_G^{(t)} = \|J_G^{(t)}\hat{u}^{(t)}\|_2$), `kappa_g_rel` ($\kappa_G^{(t)} / \kappa_G^{(1)}$), `kappa_g_smooth_rho` ($\kappa_G^{(t)} + \max(0, \rho_G^{(t)})$, Maze), `kappa_g_contractive` ($\kappa_G^{(t)}$ gated by $\rho_G^{(t)} \le 0$, Maze), `max_cell_kappa_g` (Maze), `abs_rayleigh_g` ($|\rho_G^{(t)}|$, LM).
- **Readout-Head Rules (require unembedding / classification projection at intermediate steps):** `entropy` ($H(p^{(t)})$), `max_cell_entropy` (Maze), `logit_kl` ($D_{\text{KL}}(p^{(t)} \| p^{(t-1)})$).
- **Non-Causal Reference Ceiling:** `oracle` (earliest solved step on Maze; excess NLL over per-token min-NLL step on LM).

---

## 3. Pre-Registered Primary Hypotheses & Statistical Rules

Two separate families (4 hypotheses each), each tested via two-sided paired Student-$t$ 95% CIs across $n=15$ fresh seeds (`1–15`, $\text{df}=14$, $t_{0.975,14}=2.1448$) with **Holm–Bonferroni** family-wise error control at $\alpha = 0.05$.

Decision rule: **supported** iff the two-sided 95% paired $t$-CI excludes 0 in the pre-specified direction AND passes Holm–Bonferroni; **contradicted** iff the 95% $t$-CI excludes 0 in the opposite direction; otherwise **not resolved** (sub-labelled *underpowered null* if 95% half-width exceeds target $\Delta$, else *null within target margin*).

### Family 1 — Tier 2 Maze ($7\times 7$, $n=15$ seeds `1–15`)
| ID | Paired Comparison | Metric | Predicted Dir | Target $\Delta$ |
|---|---|---|---:|---:|
| **M1** | `kappa_g − delta` | ID Exact Match @ $\bar{T}=3.0$ | `+` | `1.0 pp` |
| **M2** | `kappa_g − delta` | ID Exact Match AUC $\bar{T} \in [2,7]$ | `+` | `0.5 pp` |
| **M3** | `kappa_g − fixed_step` | ID Exact Match AUC $\bar{T} \in [2,7]$ | `+` | `0.5 pp` |
| **M4** | `kappa_g − delta` | Depth Spearman $\rho(T_{\text{stop}}, d^*)$ @ $\bar{T}=3.0$ | `+` | `0.150` |

### Family 2 — Tier 3 WikiText-2 Causal LM ($0+1$L, $n=15$ seeds `1–15`)
| ID | Paired Comparison | Metric | Predicted Dir | Target $\Delta$ |
|---|---|---|---:|---:|
| **L1** | `kappa_g − delta` | Val NLL AUC $\bar{T} \in [2,5]$ | `−` | `0.0005 nats` |
| **L2** | `kappa_g − fixed_step` | Val NLL AUC $\bar{T} \in [2,5]$ | `−` | `0.0005 nats` |
| **L3** | `kappa_g − entropy` | Val NLL AUC $\bar{T} \in [2,5]$ | `−` | `0.0100 nats` |
| **L4** | `kappa_g − delta` | Val NLL @ $\bar{T}=3.0$ | `−` | `0.0005 nats` |

---

## 4. Mandatory Secondary & Systems Audits (Non-Confirmatory, Reported in Full)

1. **FLOP-Adjusted Effective Core-Pass Frontier:** Compare every rule at matched **effective recurrent-core passes** charging `+1` pass per probed step $t < T_{\max}$ at cadence $m=1$ (and sparse cadence $m=2$) to audit whether step-matched gains pay for probe FLOPs.
2. **Readout-Head Benchmark Audit:** Compare `entropy`, `max_cell_entropy`, and `logit_kl` against `kappa_g`, `delta`, `fixed_step`, and `oracle` across both domains to test the deterministic (epistemic entropy) vs. stochastic (aleatoric entropy) domain split.
3. **True Causal State-Freeze Realism Check (Tier 3 LM):** At each seed's threshold achieving $\bar{T} \approx 3.0$, literally freeze halted tokens' hidden states $h_i^{(t)} = h_i^{(t_i)}$ for all $t > t_i$ and verify paired $|\text{PPL}_{\text{freeze}} - \text{PPL}_{\text{indep}}|$ across all 15 seeds.
4. **Alternative $J_G$ Aggregations & OOD Maze:** Report `max_cell_kappa_g`, `kappa_g_smooth_rho`, `kappa_g_contractive`, `kappa_g_rel`, `abs_rayleigh_g`, and Tier 2 OOD (`path=[9,14]`, `ood_max_steps=12`).

---

## 5. Exact Execution Commands

```bash
PYTHONPATH=code .venv/bin/python code/scripts/run_track_a_zeroshot.py \
  --benchmark maze \
  --seeds 1-15 \
  --device mps \
  --maze-output-json experiments/track_a_maze_15seed.json

PYTHONPATH=code .venv/bin/python code/scripts/run_track_a_zeroshot.py \
  --benchmark lm \
  --seeds 1-15 \
  --device mps \
  --lm-prelude-layers 0 \
  --lm-recurrent-layers 1 \
  --lm-train-steps 800 \
  --lm-lr 8e-4 \
  --lm-output-json experiments/track_a_lm_15seed.json
```
