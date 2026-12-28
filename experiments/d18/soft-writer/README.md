# Backpropagation learns a three-symbol maze rule

**All eight models trained with noise solved all 768 fresh mazes. Two of eight matched controls did the same.** Each model saw only final paths of 2–8 moves during fitting. The longest fresh path had 2,698 moves. The primary evaluation kept the symbol distributions and routing probabilities continuous. The same eight models also passed after converting both decisions to argmax.

[Locked protocol](protocol.md) · [All 16 checkpoints](fits.json) · [Per-panel scores](results.json) · [Why the rule works](bound.md) · [Original D1.8](../README.md)

## What changed

The [two-orientation study](../gradient-results.md) drew discrete symbol transitions during training. Here the writer is a continuous probability matrix, and ordinary backpropagation reaches it through the terminal mask. A matched control removes only the Gumbel noise on the writer logits. Initialization, examples, minibatch order, 22 scalar parameters, regularization and training budget are paired. The noise is off during evaluation.

The architecture supplies the goal as the wave source, the start as the moving token, a first-arrival wave, three symbol slots, antisymmetric pair scores, goal absorption and a size-dependent evaluation budget. The column penalty encourages using all symbols. The learner fits the transition matrix, neighbor scores and directional preferences. We knew D1.7's solution when designing the architecture. This establishes trainability in this setting. It leaves unrestricted discovery, learned stopping and the Jacobian hypothesis open.

## Results

Every continuous model fit **4,000/4,000** training masks. Short answers alone could not distinguish the learned rules. All eight noise-trained writers learned a repeating 0 → 1 → 2 → 0 cycle. The six failed controls decoded to the identity, even though their small probability differences carried enough information over short distances. Those six continuous models solved just 2/384 large mazes each.

| Seed | With noise, continuous | Without noise, continuous | Without noise, hard |
|---:|---:|---:|---:|
| 97201 | 768 | 49 | 1 |
| 97202 | 768 | 45 | 1 |
| 97203 | 768 | 768 | 768 |
| 97204 | 768 | 46 | 1 |
| 97205 | 768 | 50 | 1 |
| 97206 | 768 | 49 | 1 |
| 97207 | 768 | 47 | 1 |
| 97208 | 768 | 768 | 768 |

Counts are exact whole masks out of the same 768 test cases for each fit. Hard decoding with noise-trained weights also gave 768 in every row. Mean ± sample SD across seeds was 100 ± 0% for both noise-trained readouts, 29.65 ± 43.42% for the continuous controls and 25.10 ± 46.23% for the hard controls. These are eight fits on **one shared test set**. The eight pairs support a benefit in this particular training setup. They do not establish that noise is necessary.

For each noise-trained fit, both readouts matched every mask in each row below. The two length columns overlap. Every required panel and cutoff exceeded the strict 90% threshold.

| Side | Generator | Exact | Over 8 moves | Over 16 moves | Longest |
|---:|---|---:|---:|---:|---:|
| 21 | DFS | 64/64 | 60/60 | 55/55 | 154 |
| 21 | Prim | 64/64 | 58/58 | 47/47 | 56 |
| 21 | Tied | 64/64 | 63/63 | 49/49 | 77 |
| 31 | DFS | 64/64 | 60/60 | 55/55 | 236 |
| 31 | Prim | 64/64 | 63/63 | 57/57 | 68 |
| 31 | Tied | 64/64 | 64/64 | 58/58 | 93 |
| 101 | DFS | 128/128 | — | — | 2,698 |
| 101 | Prim | 128/128 | — | — | 306 |
| 101 | Tied | 128/128 | — | — | 199 |

## What the model uses

On the 384 large mazes, setting every cell to the same symbol reduced every noise-trained hard readout to **zero valid routes**. Negating the compass preferences preserved 384 valid shortest paths and the exact 256 tree paths. It changed the chosen route on every one of the 128 tied mazes. The symbols encode progress toward the goal. Direction preferences settle ties.

A [post-fit bound](bound.md) explains more than the sampled scores. On the specified static four-neighbor grids with connected endpoints, the hard rule follows canonical BFS at arbitrary size. In the ideal continuous model the same path carries more than two-thirds of all mass up to 10,000 floor cells. This is an analytical guarantee for these eight sets of weights with sufficient steps. The [rational checks](../../../code/scripts/d18/soft_certificate.py) concern the weights. They do not constitute a formal verification of the native code.

## Verification and cost

* The protocol was published at `a8e5186`, training code at `7d699f4`, all fits at `26abe6f` and scoring code at `cea5206` before new panels were generated. The proof and extra stress tests came later.
* A separate reverse BFS and ordered descent reproduced all 32,000 training labels and 768 transfer labels. Layouts were distinct up to rotation and reflection within this study. We excluded 4,430 distinct development layouts. Both weight groups share each training split.
* The native evaluator propagates a single trajectory when its probability alone proves each threshold bit. Otherwise it propagates the full distribution. A direct dense PyTorch replay reproduced the longest 2,698-move test route on all eight noisy checkpoints. Additional tests cover a 4,998-move corridor and an open 99×99 interior with many ties. Those two cases are outside the locked panels.
* Apple M4 Pro CPU, one Torch thread, Python 3.11.15, PyTorch 2.16.0, NumPy 2.4.6, Apple Clang 21.0.0. Training used 240 updates of 48 examples per fit, with ten wave and ten movement steps per example. The full job took 38.56 s including data generation. Noisy fits took 2.09 ± 0.39 s and controls 1.97 ± 0.25 s. Generation, compilation, evaluation and interventions took 194.58 s combined. Wall times include concurrent local work. No GPU, Jacobian or finite-difference calls were used in this extension.

## Reproduce

Run from the repository root with the dependencies in [code/requirements.txt](../../../code/requirements.txt) and a C++17 compiler. Keep generated files separate from published results. The evaluator rebuilds the training sets unless given a cache. Timings may differ.

```sh
export PYTHONPATH=code OMP_NUM_THREADS=1
out=$(mktemp -d)
python -m scripts.d18.soft_certificate
python -m pytest code/tests/test_soft_writer.py -q
# Re-evaluate all published checkpoints on regenerated panels.
python -m scripts.d18.soft_evaluate --out "$out/replay.json"
# Or refit both arms, then evaluate the new fits.
python -m scripts.d18.soft_writer --out "$out/fits.json" --cache "$out/train"
python -m scripts.d18.soft_evaluate --fits "$out/fits.json" --train-cache "$out/train" \
  --out "$out/results.json" --panel-cache "$out/test"
```
