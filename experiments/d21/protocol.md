# D2.1 · Protocol before fitting

[Study questions](plan.md) · [D2.0](../d20/README.md)

## Intervention and prior information

At each tick keep the old D2.0 symbol field fixed, form z = Ph from the incoming mass h, then set

    F(h) = (1 − b) z + b z² / (zᵀz)

where the square is elementwise. Use **b = 0.85** as primary, **1** as full sharpening and **0** as the linear control. Use temperature **0.24** throughout, with a separate held-out diagnostic at 0.40 without refitting. Preserve the old first-arrival wave, stay action, peak threshold > 0.5, two-tick maximum, float64 and timings. The gate has no direct endpoint, direction, position, symbol or clock input. There is no goal clamp.

These choices use an inspection of the frozen route weights before training. Across all eight models, the smallest probability of the canonical next action over local contexts appears above 0.855 at 0.24. Starting with 0.85 mass on the canonical cell gives at least 0.72675 there after the next transport, at the **next** canonical cell. Even with all the error mass in a single competitor, sharpening should restore the 0.85 invariant for both nonlinear rules. Check this numerically with conservative bounds. Also test a fixed rule that stops when displacement exceeds 0.5 and the mean probability of moving under the new mass is below 0.5. This is an additional hand-designed control, outside the learned comparison.

## Fits

Use the same 32,000 D2.0 training examples across all dynamics, checked by split digest. Use all eight D1.9 refit routes paired in order with splits 110201–110208. Per split and dynamic fit six affine five-weight controllers. The inputs are ‖y‖ − 1, ‖δ‖, the maximum of current and preceding displacement norms, one of the scalars below, and a bias. Here y = F(h), δ = y − h, s = max(‖δ‖, 10⁻⁶) and u = δ/s. The Jacobian J differentiates the entire mass update at h, including normalization, holding the discrete field fixed.

| Arm | Fourth feature |
|---|---|
| jgar | ‖Ju‖ |
| residual_only | ‖δ‖² |
| random_probe | Independent Gaussian matched to the directional JVP's training mean and population SD |
| residual_jvp | ‖Ju − u‖ |
| lookahead | ‖F(y) − y‖ / s with the same symbol field |
| stay | 1 − sum of yᵢ Pᵢᵢ |

Standardize the fourth feature on all short training ticks per fit and fold the scale and mean back into the weights for evaluation. This allows comparisons when sharpening makes derivatives small. Use a scale floor of 10⁻⁶. Other inputs and all training details follow the [D2.0 protocol](../d20/protocol.md), including final-mask supervision through tick 20, the discounted likelihood, shared initialization, minibatches, noise seed, 600 Adam updates and no selection. Record unreachable training masks. Check probes against dense PyTorch autograd and the linear identity at b = 0. Freeze all 144 gates before generating test data.

## Transfer and accounting

Generate a new shared set of 864 mazes using the D2.0 panel counts and family order, seeds 121201–121212. Exclude layouts from all three D2.0 sets up to square symmetry. Also change the goal to an adjacent cell on these same layouts (122201 + panel index). Score this challenge separately. The warmer diagnostic uses the ordinary 21 and 31 panels only (384 mazes). Use the same Gaussian stream per paired comparison, 123201 + 100 × fit index + panel index. Rotate method order by panel and fit. Time full online batches including probe work, excluding labels, compilation and training. Record wall times, rounds and extra calls, including calls with a zero tangent. Charge timeout at 2 × grid area + 1. Report across eight paired fits with sample SD.

Add one constructed stress case outside the random denominator. In a bordered two-column open strip with 2,049 interior rows, travel from upper right to lower left. The reference goes south 2,048 times then west. At every south step west is also optimal. Compare the product bound on linear corner mass using the frozen south–west logit gaps against the nonlinear invariant. This is a deliberately selected counterexample, not a sampled prevalence estimate.

## Decisions

1. **Path stability.** Independently of any halting rule, read the peak mask at the geometric deadline 2d + 1 using an ungated diagnostic. Require perfect fresh and strip masks in every primary fit and failure on the strip in every matched linear fit. Report the random-only difference separately.
2. **Learned timing.** Require every primary JVP fit to stop exactly on time on all training, ordinary, adjacent and strip cases, and beat each matched residual and noise gate by ≥10 percentage points in ordinary on-time rate. Report ordinary exact accuracy separately.
3. **Distinct Jacobian benefit.** Require learned timing, plus either ≥10 points more ordinary on-time success than every non-Jacobian alternative including the fixed rule, or ≥10% lower summed ordinary latency than every equally timely alternative in every fit with at least one such alternative. Compare with the residual JVP too. A numerical difference from lookahead alone is insufficient.

The invariant and strip are predictions from inspecting existing weights. The fresh panels test behavior after the protocol is frozen. Keep the three claims separate and report all failures.
