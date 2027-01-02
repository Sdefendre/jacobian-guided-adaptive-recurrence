# D3.5 · Supplemental prediction before the reversed run

[Protocol](protocol.md) · [First recording](first.json)

The first crossover session passed the changed-batch test by a narrow margin on repeat. The whole-session criteria stay frozen. This separate prediction uses the first recording only and must be judged on the second session only.

The ordinary S512 batches at L = 640 lost mean time with Switch640 in the natural and crossover sweeps, against both corresponding Direct256 calls. At L = 704 and 767 the earlier switch saved 1.92% and 5.89% on the original calls and 1.48% and 2.83% on repeat. For those same two batches the CPU finished last in every Direct256 round, while the synchronous Metal call came back last in 95 of 160 Switch640 rounds.

1. **Later switch.** On the two fresh crossover batches S576 and S639 (L = 704 and 767), predict that Switch640 will have a lower batch mean than Direct256 on each, and SwitchRepeat a lower mean than DirectRepeat on each. Require both batches to change allocation and all four comparisons to win. The test uses measured calls, without constructing a new dispatcher.
2. **Ordinary S512.** Separately predict that the earlier switch will lose both ordinary S512 batch means against the corresponding direct measurements, including both repeats. Score the two sweeps separately and require all four comparisons. Report the controlled batches even if they disagree.
3. **Which side finishes last?** On the two later crossover batches combined, predict a strict majority of rounds with CPU last for Direct256 and DirectRepeat, and Metal returning last for Switch640 and SwitchRepeat. Ties favor neither. Require all four directions. This is a description of overlapping host timings, not proof of a causal mechanism.

Keep all calls. The three supplemental predictions cannot change any registered result. These data leave the gap from L = 641 to 704 largely untested and cannot locate an optimal switch.
