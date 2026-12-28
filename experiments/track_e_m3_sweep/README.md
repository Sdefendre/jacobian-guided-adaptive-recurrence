# Track E counterbalanced sweep

The maintainer approved lengths 512 and 1024 with randomized/counterbalanced configuration order, recorded background load and same raw reporting, on [PR #24, 2026-12-28 UTC](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/pull/24#issuecomment-8134298404). The original fixed-order 256 pilot remains unchanged. This directory includes a distinct revised L256 measurement under the new order, for within-protocol comparisons. See RESULTS.md for observed measurements and appropriate limitations.

## Method

Same frozen random FP32 Track A model, CPU-built weights/anchor/token prefixes, batch 1, width 256, heads 8, FFN 1024, one recurrent layer, max positional length 1024, six fixed recurrent updates, no gate/training/readout. Pin upstream core/lm/probes at ed691c22405c2299083191464e899392d1131b6b. Native MPS fallback disabled. The per-token exact JVP and direct residual FD (step 5e-4), normalized residual and random scalar controls, no-probe baseline, cadence 1 and 2, and no final probe remain the same as the approved pilot. Retain six base passes and count FD extra passes 5/3 versus 5/3 distinct JVP calls, not FLOP parity.

Each seed (1,2,3), length and backend gets 5 interleaved warmup rounds and 20 interleaved timed rounds, all nine configs once per round. Each nine-round block shuffles a base permutation with independent Python RNG addressed by seed/length/backend/phase/block, then rotates by round index. Over 20 timed rounds each config occupies each position 2 or 3 times; the concrete orders are retained in order.json. RNG resetting for random controls occurs before timer, using seed/cadence/phase/round, with actual scalar draws within timed region. Each config's first timed final state is saved and compared after the first round against same-round no-probe state; baseline position can vary. CPU then MPS, seeds and lengths remain fixed order; no claim of counterbalancing those factors.

Only recurrent updates plus scheduled diagnostics and random control draws within synchronized timed region; no model setup, embedding/prelude, readout, RNG reseeding, transfer, logging, serialization or resource sampling included. Numerical diagnostics are untimed, using same native state schedule or shared CPU state schedule with each backend's own G baseline. No preregistered error tolerance or task accuracy.

Aggregate snapshots outside timer at setup, between each round, and finish: UTC, OS loadavg 1/5/15 min (includes own process), logical CPU count, peak process RSS, system-wide memory-pressure free percentage and MPS current/driver allocated bytes. Guard stops on two consecutive snapshots above logical-core count in 1-min load, <15% free percentage, >8 GiB peak process RSS, >12 GiB MPS driver allocations, or unavailable memory-pressure reading on Mac. This is not exclusive access or comprehensive background load isolation. Thermal/power instrumentation limitations are described in RESULTS.md. No individual process data or account IDs recorded. Original raw schema retained and order/resources/completion metadata added.

## Reproduce

From a checkout containing this contribution, with pinned upstream files, on Apple Silicon. Use a fresh working directory/disposable venv or a verified existing environment. This package has no downloaded model weights or wheel binaries; installation from official PyPI hashes is optional if an exact audited existing environment is available.

```sh
python3.12 -m venv .venv-track-e
.venv-track-e/bin/python -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: --no-deps --require-hashes -r experiments/track_e_m3_sweep/requirements-hashed.txt
.venv-track-e/bin/python -m pip check
.venv-track-e/bin/python -B code/scripts/run_track_e_m3_sweep.py --verify-only
(cd code && ../.venv-track-e/bin/python -B -m unittest discover -s tests -p 'test_track_e_m3_*.py' -v)
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-track-e/bin/python -B code/scripts/run_track_e_m3_sweep.py --expected-torch 2.8.0 --smoke --lengths 8 --seeds 1 --warmup 1 --repeats 2 --threads 4 --backends cpu mps --out rerun-sweep-smoke
# Inspect failures, integrity, order and completion before continuing.
for L in 256 512 1024; do
  PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-track-e/bin/python -B code/scripts/run_track_e_m3_sweep.py --expected-torch 2.8.0 --seeds 1 2 3 --lengths "$L" --warmup 5 --repeats 20 --threads 4 --backends cpu mps --out "rerun-sweep-L$L" || break
  .venv-track-e/bin/python -B code/scripts/verify_track_e_m3_sweep.py "rerun-sweep-L$L" "$L" || break
done
```

Use fresh output names. The strict verifier expects complete native CPU/MPS datasets, not partial guard stops or smoke. Timings need not be byte-identical on rerun. To verify historical captured files without torch:

```sh
(cd experiments/track_e_m3_sweep && shasum -a 256 -c SHA256SUMS)
for L in 256 512 1024; do
  python3 -B code/scripts/verify_track_e_m3_sweep.py "experiments/track_e_m3_sweep/L$L" "$L" || break
done
```

## Clean rerun and AI disclosure

The [clean rerun](CLEAN_RERUN_VERIFICATION.md) completed on 2026-12-28, 01:10:44–01:13:48 UTC at `5c9241d`. All three lengths passed strict verification with zero guard stops. Each `errors.csv` matched the original byte for byte.

AI tools assisted with implementation, execution of both sweeps, verification and manuscript drafting. These checks do not constitute personal verification by Andre Shmelkov.
