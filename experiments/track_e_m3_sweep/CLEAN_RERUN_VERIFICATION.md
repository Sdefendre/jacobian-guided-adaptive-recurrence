# Track E clean rerun verification

The AI-assisted rerun used a clean checkout of `5c9241d` (`5c9241defe9d0851e1558e8eaa282f368c82c1ff`) on the same Apple M3 Pro, 2026-12-28 01:10:44–01:13:48 UTC. It followed the [sweep protocol](README.md#reproduce) with Python 3.12.10, PyTorch 2.8.0 and MPS fallback disabled.

## Six-update latency in the rerun (ms)

Each cell gives the mean ± sample SD of three seed medians (seeds 1–3, 20 timed rounds each). The [original sweep](RESULTS.md) supplies the manuscript values. Timing varies between runs.

| L | Backend | No probe | FD c1 | JVP c1 | FD c2 | JVP c2 |
|---:|---|---:|---:|---:|---:|---:|
| 256 | CPU | 13.801 ± 4.372 | 25.714 ± 7.354 | 64.169 ± 16.398 | 21.133 ± 6.398 | 42.208 ± 10.331 |
| 256 | MPS | 4.646 ± 0.294 | 8.796 ± 0.402 | 30.192 ± 2.989 | 7.151 ± 0.358 | 19.708 ± 1.385 |
| 512 | CPU | 20.050 ± 1.484 | 37.232 ± 2.801 | 85.638 ± 8.087 | 30.100 ± 1.755 | 59.318 ± 5.250 |
| 512 | MPS | 9.445 ± 0.625 | 17.393 ± 0.937 | 51.676 ± 5.411 | 14.598 ± 1.097 | 34.470 ± 2.543 |
| 1024 | CPU | 60.029 ± 0.868 | 112.486 ± 1.498 | 224.478 ± 2.521 | 91.759 ± 1.046 | 160.289 ± 2.863 |
| 1024 | MPS | 20.873 ± 0.802 | 38.799 ± 1.682 | 103.831 ± 2.958 | 31.883 ± 1.173 | 70.774 ± 2.443 |

## Verification

All three lengths passed `code/scripts/verify_track_e_m3_sweep.py` (3/3 strict PASS, 0 guard stops, 0 failures). Each rerun’s `errors.csv` was compared byte for byte with the corresponding file at `5c9241d` using `cmp`.

| L | Strict verifier | Timings | Finite comparison rows | State and probe checks | `errors.csv` |
|---:|---|---:|---:|---:|---|
| 256 | PASS | 1,080 | 24,576 | 54 | Byte-identical |
| 512 | PASS | 1,080 | 49,152 | 54 | Byte-identical |
| 1024 | PASS | 1,080 | 98,304 | 54 | Byte-identical |

The verifier checked the saved summaries, configuration order, resource records and first-round state and probe counts. Byte equality applies only to the numerical error files. This summary omits the raw rerun logs.
