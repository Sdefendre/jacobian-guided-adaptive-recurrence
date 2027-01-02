# When does a noisy sensitivity probe first look small?

This is a theoretical diagnostic for Estimator 2 (working paper §3.3). Consider a hypothetical gate that stops when the reported RMS is at most $\tau$. Its error event here is declaring low RMS when the instantaneous true RMS exceeds $\tau$. This says nothing by itself about prediction correctness, spectral contraction or the gate learned by JGAR.

## Same singular values, different decisions

Take $D=2$ and a Jacobian with first row $(1,1)$ and second row zero. Its true squared RMS $\mu=\|J\|_F^2/D$ is one. Each independent Rademacher probe gives $X=\|Jv\|^2/D$ equal to zero or two with equal probability. For $K$ probes the sample mean is $2B/K$ with $B$ binomial with parameters $K,1/2$. Rotate the input coordinates so the first row becomes $(\sqrt{2},0)$. The singular values stay fixed but now $X=1$ surely.

For the first matrix at threshold $0.7$, the one-look error probability is $p=\Pr(B\le\lfloor0.49K/2\rfloor)$. The implementation's squared floor of $10^{-6}$ leaves this event unchanged. With a constant Jacobian and fresh independent signs at every look the chance of at least one error in 16 looks is $1-(1-p)^{16}$. With the same signs reused at every look it stays at $p$ for this constant matrix. The rotated matrix has zero errors in either case.

| JVPs per look | One look | Up to 16 fresh looks |
|---:|---:|---:|
| 1 | 0.500000 | 0.999985 |
| 4 | 0.062500 | 0.643926 |
| 8 | 0.035156 | 0.435958 |
| 16 | 0.010635 | 0.157244 |
| 32 | 0.001051 | 0.016687 |
| 64 | 0.000012 | 0.000195 |

Worst-case probe cost is $16K$ JVPs. Stopping at the first crossing gives expected cost $K(1-(1-p)^{16})/p$ for $p>0$, by summing survival probabilities. These are analytical operation counts. No training or speed comparison is involved.

## A conservative gate for adaptive trajectories

At each of at most $T$ looks, condition on the past, including the current Jacobian and the choice to probe it. Assume a fixed deterministic Jacobian during that look and fresh independent signs. Allow the next state to depend on earlier probes. For one example assume the transition does not mix batch elements. Write $A=J^\top J/D$. Expanding the quadratic form gives

$$X=\mathrm{tr}(A)+2\sum_{i<j} A_{ij}v_i v_j,\qquad \mathrm{Var}(X)=4\sum_{i<j} A_{ij}^2.$$

Distinct sign pairs are uncorrelated, including pairs that share one index. Since $A$ is positive semidefinite, $\mathrm{tr}(A^2)\le\mathrm{tr}(A)^2$, hence $\mathbb E X^2\le3\mu^2$. For $\mu>0$ and $s\ge0$, the inequality $e^{-u}\le1-u+u^2/2$ for nonnegative $u$ yields

$$\mathbb E e^{-sX/\mu}\le \exp(-s+3s^2/2).$$

Apply Markov's inequality to the product of $K$ such exponentials and choose $s=\delta/3$. Then $\Pr(\bar X\le(1-\delta)\mu)\le\exp(-K\delta^2/6)$ for $0<\delta\le1$.

For a target RMS $b>0$ and family error budget $\alpha$, take $\delta=\sqrt{6\log(T/\alpha)/K}$. If $\delta>1$, abstain. Otherwise require observed RMS at most $b\sqrt{1-\delta}$. On any surviving history with $\mu>b^2$, this decision implies the lower-tail event above, even with the implementation's floor. Its conditional probability is at most $\alpha/T$. Average over histories and sum over looks to bound the chance of any false declaration by $\alpha$. A forced final exit makes no low-RMS claim.

For $T=16$ and $\alpha=0.05$ the bound is vacuous for $K\le34$. At $K=64$ the observed RMS must be at most $0.5144b$. This conservative sufficient condition illustrates the cost of a distribution-free guarantee within this probe model. It is not a lower bound on necessary compute. Reusing probes on adaptive states, selecting the best of several gates after observing the signs, or testing multiple tokens requires separate analysis.

## Reproduction

From the repository root, run:

    python code/scripts/hutchinson_stopping.py
    PYTHONPATH=code python -m unittest discover -s code/tests -p test_hutchinson_stopping.py

The script uses rational arithmetic for the binomial probabilities. Tests enumerate small sign spaces and compare the repository's JVP probe against both matrices on CPU (seed 37, 8,192 examples, four probes). The stochastic check tests the implementation only. The table is exact up to rounding.

## A matched-cost alternative for small blocks

What if we replace the independent signs within a look by orthogonal signs? For a power-of-two dimension $D>1$, take a Hadamard matrix with entries $\pm1$, multiply each column by an independent random sign, and sample $K\le D$ rows uniformly without replacement. Refresh the column signs and row sample each look. Every row is marginally Rademacher. Conditional on the column signs, the population mean of the $D$ quadratic forms is exactly $\mu$ by orthogonality.

Let $V$ be the variance of one row conditional on the column signs. The covariance between any two distinct sampled rows is $-V/(D-1)$ since the sum of all rows' quadratic forms is constant. Averaging over the column signs gives

$$\mathrm{Var}(\bar X_{\mathrm{orth}})=\frac{D-K}{D-1}\frac{\mathrm{Var}(X)}{K}.$$

The conditional mean is constant so there is no between-randomization variance term. This saves little when $K\ll D$, but gives an exact answer for a full block. In the two-dimensional example, two orthogonal JVPs remove the error entirely, compared with a one-look probability of $1/4$ for two independent JVPs. This comparison counts JVPs only. The independent-probe exponential bound above does not automatically extend to the dependent rows, and reduced variance alone does not order tail probabilities.
