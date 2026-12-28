# Track E: Apple M3 Pro L256 pilot (draft)

Read [RESULTS.md](RESULTS.md) for the dated measurements and limitations. [PROTOCOL.md](PROTOCOL.md) is the original historical scope document, preserved for provenance; its earlier cloud-only status and archive-specific commands are superseded here. The maintainer approved the fixed-depth, randomly initialized FP32 Track A protocol in [issue #21](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/21#issuecomment-8133896498). No live training, weights, or paid compute used. AI-assisted run on Andre's actual Mac; personal rerun/check and manuscript approval pending.

## Files and source identity

All nine captured L256 files (timing/error CSVs, summaries, environment, failures, integrity and raw JSON) are byte-identical to the original archive. No private paths, account names, model weights, binary wheels or environments are included. `original_harness.py` preserves the exact measured SHA256 b2226385bc28fce35142d1516abb7a5c5cbbc407491d4007a0bf5c2cd4261128 for provenance only. The runnable repository script `code/scripts/run_track_e_m3_pilot.py` has only its upstream source directory locator adapted, SHA256 6fe783967b939fa044976ac6b8677710f94189e8cbefb43e2b2752877202d080; the adapted runner was tested on tiny CPU/MPS smoke, not rerun at L256. No duplicate upstream implementation is vendored. The runner verifies the exact three upstream source blob IDs from base commit ed691c22405c2299083191464e899392d1131b6b before import and fails closed on mismatch. Use the pinned base plus this contribution, not an arbitrarily changed checkout.

`SHA256SUMS` covers this directory's files except itself. `wheel-manifest.json` records official PyPI wheel hashes and URLs; the requirements lock is specific to macOS arm64 Python 3.12.10. Original environment bytes retain an obsolete pending approval string, superseded by the dated confirmation above, not changed after the experiment.

## Verify captured pilot without PyTorch or downloads

From the repository root:

```sh
(cd experiments/track_e_m3_l256 && shasum -a 256 -c SHA256SUMS)
python3 -B code/scripts/verify_track_e_m3_pilot.py experiments/track_e_m3_l256
```

This strict stdlib checker is for the complete saved M3 L256 pilot (not smoke or incomplete fallback runs). There are 24,576 numerical comparison records, not independent observations. It independently confirms raw JSON/CSV parity, coverage, error arithmetic, timing summaries and final state/probe count checks. The original verification log is preserved.

## Reproduce on Apple Silicon in fresh scratch

Use an isolated, already vetted Python 3.12.10 and PyTorch 2.8.0 environment, or build one using the pinned official wheels. From repository root:

```sh
python3.12 -m venv .venv-track-e
.venv-track-e/bin/python -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: --no-deps --require-hashes -r experiments/track_e_m3_l256/requirements-hashed.txt
.venv-track-e/bin/python -m pip check
.venv-track-e/bin/python -B code/scripts/run_track_e_m3_pilot.py --verify-only
(cd code && ../.venv-track-e/bin/python -B -m unittest discover -s tests -p test_track_e_m3_pilot.py -v)
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-track-e/bin/python -B code/scripts/run_track_e_m3_pilot.py --expected-torch 2.8.0 --smoke --lengths 8 --seeds 1 --warmup 1 --repeats 1 --threads 4 --backends cpu mps --out rerun-smoke
# Inspect failures.json, integrity.json and errors.csv; stop if incorrect.
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-track-e/bin/python -B code/scripts/run_track_e_m3_pilot.py --expected-torch 2.8.0 --seeds 1 2 3 --lengths 256 --warmup 5 --repeats 20 --threads 4 --backends cpu mps --out rerun-pilot
.venv-track-e/bin/python -B code/scripts/verify_track_e_m3_pilot.py rerun-pilot
.venv-track-e/bin/python -B code/scripts/run_track_e_m3_pilot.py --rebuild rerun-pilot
```

Timing is not expected to be byte-identical between runs. Use fresh output names. A tiny smoke is not a benchmark. If native MPS is unsupported, keep its failure separate, do not present fallback-enabled measurements as native. No L512/L1024 sweep until written review.

## Tests

The six focused stdlib tests cover scheduling, source identity, source imports/syntax, aggregation, fixed loop state/pass semantics, and nearest-rank p95. Source-specific checks skip if upstream changes, but the runner itself refuses source drift. No platform timing assertion is in CI. The adapted smoke/test verification summary is sanitized and separate from captured L256 data; no full upstream suite claim. See `adapted-smoke-verification.log`.

Original capture package SHA256: 1538c5ee34b24517065ec82ff2a4b85ff725ea88a1e6886ee0b4287380c03c9b. No final benchmark or manuscript authorship claim.
