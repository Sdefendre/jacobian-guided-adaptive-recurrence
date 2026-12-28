# JGAR Track E — approved pilot scope (not results)

Scope accepted by maintainer on [issue #21](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/21#issuecomment-8133713067). Public JGAR pin `ed691c22405c2299083191464e899392d1131b6b`; included minimal MIT source files are verified against Git blob IDs before import, with unrelated package init bypassed. The code has been prepared by an AI assistant; Andre has not personally verified or run it. Hardware benchmark is not complete. The maintainer explicitly approved both modeling and timing choices on 28 December 2026 UTC ([confirmation](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/21#issuecomment-8133896498)). Length-256 pilot authorized; written review still required before full sweep.

## Pilot

Frozen randomly initialized FP32 eval Track A architecture (vocab 256, width 256, 8 heads, FFN 1024, 0 prelude/1 recurrent layer, 6 steps), CPU-built model and anchor from seed 1/2/3 and fixed synthetic token generator. No checkpoint, training, model download, or external data. Maintainer approved random frozen initialization and the 1024-position table, shared weights and input/position prefixes across backends and lengths. Preregistered trained baseline used length 128; this pilot makes no task-quality claim. Length 256 pilot only; lengths 512/1024 must wait for written protocol review. Batch 1. Seeds 1/2/3, 5 warmups, 20 timed repetitions each; 9 configurations × 3 seeds × 20 timed repetitions = 540 timing rows per backend; 1,080 total if both CPU and MPS succeed, plus warmups. Default 4 CPU torch threads and one interop thread. Preserve this setting and exact device/OS/environment facts.

All modes use custom fixed state evolution `h←h+G(h)` where direct core residual `G(h)` is reused; same weights and anchor in each seed, no gate, source model forward not used. Timing begins after synchronization and ends after synchronization of last work. Excludes model construction, input embeddings/prelude norm, cloning, readout, CPU transfer, logging, serialization; includes six recurrent passes, scheduled diagnostics and random control RNG draws. Probe at steps 1–5 for cadence 1 or 1,3,5 for cadence 2; no probe at final step 6; no-probe once. Native `torch.func.jvp` through upstream exact residual helper, direct-G FD with per-token scalar 5e-4 through upstream direct helper (not halved again). Maintainer-approved residual-only scheduled normalized ratio of residual/state norms, no gate. Maintainer-approved random control matches upstream draws of κ, ρ and ν; output ignored, no gate. FD 11 or 9 effective core passes incl base six; JVP separate exact calls 5/3 (no invented FLOP equivalence). Native MPS with fallback disabled; if unsupported log failed operation and traceback. Optional separate fallback-enabled invocation is labelled MPS fallback enabled (cannot infer every operation is native). Do not merge with native results.

Numerics are outside timing. On each backend's own six-state schedule compare per-token FD and exact JVP on identical h, anchor and G direction. If MPS exact unsupported, CPU-replay exact on same copied native h/G direction and CPU canonical weights/anchor, clearly labelled combined FD/backend difference. Complementary shared CPU-state schedule freezes h and anchor across devices; use each device’s own native G baseline and perturbation, compare to CPU exact with direction from native G, log native G drift. No subtracting baseline across devices. Raw per-token κ/ρ, absolute error, and median/max grouped by backend/ref/seed/cadence. Timing summaries within seed median and nearest-rank p95, then mean/sample SD across seed summaries; added ms and pct use same seed/backend no-probe median. Review failures, expected row counts, finite values, final-state parity and scheduled probe counts. Missing rows or failed configs are incomplete and not publishable as complete benchmark. No numerical tolerance promised before pilot.

## Reproduce draft on Mac (existing approved Python/PyTorch environment)

Unzip in a fresh scratch directory. This archive does not install PyTorch or any packages. Choose an existing vetted PyTorch environment; record exact version and Python version, then run:

```sh
python3 -B pilot.py --verify-only
python3 -B -m unittest -v test_pilot.py
python3 -B -c 'import torch; print(torch.__version__); print(torch.backends.mps.is_available())'
TORCH_VERSION=$(python3 -B -c 'import torch; print(torch.__version__)')
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 -B pilot.py --expected-torch "$TORCH_VERSION" --smoke --lengths 8 --seeds 1 --warmup 1 --repeats 1 --backends cpu mps --threads 4 --out mac-smoke
# STOP and inspect failures.json, integrity.json, errors.csv, timing counts before next command.
PYTORCH_ENABLE_MPS_FALLBACK=0 python3 -B pilot.py --expected-torch "$TORCH_VERSION" --threads 4 --out mac-pilot
python3 -B pilot.py --rebuild mac-pilot
```

Smoke uses smaller width/FFN and tiny length, explicitly `SMOKE_NOT_PILOT`; never report as M3 pilot. Output dirs must be new. Optional separate fallback-enabled run (only after documenting unsupported native operation) uses `PYTORCH_ENABLE_MPS_FALLBACK=1` and `--backends mps --out mac-fallback`; those timings have their own environment/output label. Native run is the primary result. A script and raw data only become a valid contribution after the user personally verifies clean rerun and raw logs and written review. No external posting or PR done by this package.

## What has been tested

Cloud Linux x86_64 Python 3.12.16, no installed PyTorch. Six stdlib tests passed: schedule, source hashes, AST import/syntax audit, summary aggregation synthetic fixture, gate-free loop call-count/state fixture, p95. Smoke exited at explicit missing dependency before source import and before any benchmark, so no actual timings or numerical errors exist. No Mac access during original cloud testing and no MPS claim; `torch-blocker.txt` records the failure. `test-output.txt` records the successful stdlib checks. Static audit: read relevant three pinned files, imports restricted to standard Python/torch, searched for network/filesystem/process/exec/load calls, and no setup script executed. No installer or weight download. Numeric correctness, exact target runtime and backend operator support remain unverified.

Version note: the original validated harness is intentionally unchanged (SHA256 `b2226385bc28fce35142d1516abb7a5c5cbbc407491d4007a0bf5c2cd4261128`). Its `environment.json` weight-policy string may still read “author confirmation pending”; the timestamped approval above supersedes that historical label.
