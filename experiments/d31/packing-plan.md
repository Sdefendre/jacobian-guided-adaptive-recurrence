# Exploratory GPU ordering diagnostic

An observation during the second session motivates this **post hoc** test. On some main batches with Q just below 128, Fixed256 took longer on Metal than on batches with Q equal to 128. The GPU still received the same numbers of each family. A maze with a longer solve may have landed in an earlier group of four packed cases. We have no hardware trace establishing why.

Use the existing 24 main batches, eight fits and the exact 256 GPU cases selected by Fixed256. No new end-to-end timings or changes to the live test. Measure only the GPU command duration as a diagnostic. Test three permutations of the same members.

- **Stable** keeps the original ranking.
- **Axes** breaks ties at a score of six. Place cases with blocked samples in both orientations before cases with all six in one orientation. Preserve order within the two groups. Use only maze tokens. The test asks whether this separates a short case from a run of longer ones.
- **Swap** starts from Axes and exchanges the 128th and 129th cases. This changes two entries across a four-case boundary.

Warm the packed kernel, then run all six permutations of the three conditions as timing rounds in each block. Rotate the starting round between blocks. Use the median device time. Verify each GPU membership, original inputs and canonical masks, earliest ticks and identical per-grid work after undoing the permutation. Record all calls. Compare Axes with Stable separately when the order changes and when it stays the same. Compare Swap with Axes across the full set. Never combine these device-only measurements with the registered caller-time results. Any practical gain must survive an independent live test with the ordering cost included.
