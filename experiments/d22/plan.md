# D2.2 · Does the D2.1 improvement survive GPU execution?

[D2.1](../d21/README.md) made the learned stay controller faster on a sparse float64 CPU implementation. The strongest result came from full sharpening, which also drives tiny probabilities to zero. A different floating-point format, execution model or maze topology could erase that advantage.

Run the frozen study on a real Apple GPU. Compare full sharpening with the original cool linear rule and with linear transport at the same temperature. Separately test the mixed Jacobian gate, lookahead, learned stay, residual-only and matched-noise controls. Compare the outputs against the CPU implementation. Include actual online stopping and charge the probes. Test unfamiliar layouts with long detours, open space, rooms and repeated tied moves. Hold every fit fixed and record the protocol before generating the evaluation set.

Distinguish time on the GPU, elapsed time seen by the caller, and CPU time. Quicker execution than a different GPU rule does not by itself show acceleration over the CPU. Keep failures and make the measured scope explicit.
