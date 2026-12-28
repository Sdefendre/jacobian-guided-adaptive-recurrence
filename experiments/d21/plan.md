# D2.1 · Does a nonlinear mass update give the Jacobian a useful signal?

[D2.0](../d20/README.md) could stop on time, but its linear mass step made the directional Jacobian probe algebraically equivalent to an ordinary lookahead. A cheap stay statistic matched both. We will test a soft route whose next state depends nonlinearly on how widely its mass has spread.

Apply the existing local transition, then sharpen the resulting probability distribution by squaring and renormalizing it. Compare full sharpening, a mixture with a linear skip, and the original linear transport at a common temperature. Full sharpening may suppress the derivative near a concentrated state. The skip tests whether retaining some sensitivity helps. Freeze the same eight route models, reuse the short training splits, and refit every stopping rule with identical capacity and training budgets.

Three questions require separate evidence.

1. Does the nonlinear update preserve a correct path on long, ambiguous mazes? Can a bound on local transition probabilities explain any change?
2. Can the actual directional derivative tell when to stop better than residual-only, matched noise, ordinary lookahead and a cheap stay statistic?
3. Do any savings survive charging for online probes? A single earlier tick can be worth very little.

Publish the protocol and implementation before fits and freeze all weights before generating the new evaluation cases. Retain failures. This is an exploratory study of a structured maze solver.
