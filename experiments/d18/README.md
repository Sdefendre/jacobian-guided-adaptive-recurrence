# D1.8 · Gradient discovery of the D1.7 maze solver

Official scores are not written yet. The [plan](plan.md) and [locked protocol](protocol.md) are frozen before fitting.

D1.7 enumerated every three-symbol program and found 16 that matched short final answers, then solved 384/384 unseen 101×101 mazes. This experiment asks whether random sampling, hill-climbing, a learned sampler, straight-through gradients through that same family, or an unrestricted neural cellular automaton can recover a solver from the same kind of answers without enumerating the family.

## Reproduction

Use Python 3.11, the repository requirements, and a C++17 compiler. Run from the repository root. The drivers refuse to replace saved records.

```sh
export PYTHONPATH=code OMP_NUM_THREADS=2
python -m unittest discover -s code/tests -v
python -m pytest code/tests/test_d18.py -q
python -m scripts.d18.fit --out experiments/d18/fits.json --cache experiments/d18/arrays --arm random,climb,reinforce
python -m scripts.d18.evaluate --fits experiments/d18/fits.json --out experiments/d18/transfer.json
```

Straight-through and neural arms need PyTorch. They are separate fits (`--arm ste` or `--arm neural`) and write `neural_<seed>.pt` next to the study file. Development pilots that used seeds 718xx live outside this folder and are not official scores.
