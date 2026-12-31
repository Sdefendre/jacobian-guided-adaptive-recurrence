"""Matrix-free Jacobian--vector product (JVP) sensitivity probes for JGAR.

Implements the three estimators and finite-difference surrogate described in
Section 3.3 of the JGAR working paper:
  1. Trajectory-aligned directional contraction ratio (1-JVP, deterministic).
  2. Dimension-normalized Hutchinson Frobenius norm estimator (K-JVP, unbiased).
  3. Amortized power-iteration spectral norm estimator (1-JVP + 1-VJP).
  4. Forward finite-difference directional surrogate (for kernels lacking JVP).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Callable, Iterator, Optional, Tuple

import torch
from torch import Tensor


def _batch_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Compute per-example L2 norm across all non-batch dimensions."""
    return x.flatten(1).norm(dim=1).clamp_min(eps)


def _normalize_batch(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Normalize each example in a batch to unit L2 norm."""
    norms = _batch_norm(x, eps=eps)
    view_shape = (-1,) + (1,) * (x.ndim - 1)
    return x / norms.view(view_shape)


def rng_state(device: torch.device) -> Tensor:
    """Return the state of the generator that dropout draws from on ``device``."""
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    if device.type == "mps":
        return torch.mps.get_rng_state()
    return torch.get_rng_state()


def _set_rng_state(state: Tensor, device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.set_rng_state(state, device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state)
    else:
        torch.set_rng_state(state)


@contextmanager
def replay_rng(state: Optional[Tensor], device: torch.device) -> Iterator[None]:
    """Re-run a step under the dropout masks drawn from ``state``, then restore the generator.

    Finite differences divide F(h + eta * u_hat) - F(h) by eta, so both evaluations need the
    same masks. ``None`` (no dropout) leaves the generator untouched.
    """
    if state is None:
        yield
        return
    current = rng_state(device)
    _set_rng_state(state, device)
    try:
        yield
    finally:
        _set_rng_state(current, device)


def directional_contraction_jvp(
    step_fn: Callable[[Tensor], Tensor],
    h: Tensor,
    delta_h: Tensor,
    detach_inputs: bool = True,
    per_token: bool = False,
    eps: float = 1e-6,
) -> Tensor:
    """Estimator 1: Deterministic 1-JVP trajectory-aligned contraction ratio.

    Evaluates kappa^(t) = || J_h^(t) u_hat^(t) ||_2 where u_hat^(t) is the unit
    tangent vector aligned with the actual refinement step delta_h = F(h) - h.

    Args:
        step_fn: Differentiable single-step transition h -> F_theta(h, u).
        h: Current hidden state of shape (B, L, d) or (B, D).
        delta_h: Refinement update F_theta(h, u) - h with same shape as h.
        detach_inputs: If True (default), detaches primal/tangent inputs so
            gradients do not flow through the JVP graph (prevents Jacobian
            gaming and avoids second-order backprop).
        per_token: If True and h is 3D (B, L, d), returns per-token norms
            of shape (B, L) scaled by sqrt(L) so magnitudes remain comparable.
        eps: Numerical stability constant.

    Returns:
        Tensor of shape (B,) if per_token=False else (B, L).
    """
    primal = h.detach() if detach_inputs else h
    tangent = _normalize_batch(delta_h.detach() if detach_inputs else delta_h, eps=eps)

    _, jvp_out = torch.func.jvp(step_fn, (primal,), (tangent,))

    if per_token and jvp_out.ndim == 3:
        seq_len = jvp_out.shape[1]
        return jvp_out.norm(dim=-1) * math.sqrt(seq_len)
    return jvp_out.flatten(1).norm(dim=1)


def hutchinson_frobenius_jvp(
    step_fn: Callable[[Tensor], Tensor],
    h: Tensor,
    num_probes: int = 1,
    detach_inputs: bool = True,
    per_token: bool = False,
    eps: float = 1e-6,
) -> Tensor:
    """Estimator 2: Dimension-normalized Hutchinson Frobenius sensitivity.

    Draws K i.i.d. Rademacher probe vectors v_k in {-1, +1}^D and computes
      nu_F^(t) = sqrt( (1 / (K * D)) * sum_k || J_h^(t) v_k ||_2^2 ).

    Args:
        step_fn: Differentiable single-step transition h -> F_theta(h, u).
        h: Current hidden state of shape (B, L, d) or (B, D).
        num_probes: Number of Monte Carlo Rademacher probes K >= 1.
        detach_inputs: If True, detaches primal input h.
        per_token: If True and h is 3D (B, L, d), returns per-token RMS
            sensitivity of shape (B, L).
        eps: Numerical stability constant.

    Returns:
        Tensor of shape (B,) if per_token=False else (B, L).
    """
    if num_probes < 1:
        raise ValueError(f"num_probes must be >= 1, got {num_probes}")

    primal = h.detach() if detach_inputs else h
    state_dim = primal[0].numel()
    accum = None

    for _ in range(num_probes):
        v = torch.empty_like(primal).bernoulli_(0.5).mul_(2.0).sub_(1.0)
        _, jvp_out = torch.func.jvp(step_fn, (primal,), (v,))
        if per_token and jvp_out.ndim == 3:
            sq = jvp_out.pow(2).mean(dim=-1)
        else:
            sq = jvp_out.flatten(1).pow(2).sum(dim=1) / float(state_dim)
        accum = sq if accum is None else accum + sq

    return (accum / float(num_probes)).clamp_min(eps).sqrt()


def amortized_power_iteration_step(
    step_fn: Callable[[Tensor], Tensor],
    h: Tensor,
    q: Tensor,
    eps: float = 1e-6,
) -> Tuple[Tensor, Tensor]:
    """Estimator 3: One amortized power-iteration step for top singular value.

    Computes w = J_h q via one forward-mode JVP, estimates sigma_max ~ ||w||_2,
    and updates q_next = normalize(J_h^T w) via one reverse-mode VJP.

    Args:
        step_fn: Differentiable single-step transition h -> F_theta(h, u).
        h: Current hidden state of shape (B, ...).
        q: Current unit right singular vector estimate of shape (B, ...).
        eps: Numerical stability constant.

    Returns:
        (sigma_hat, q_next) with shapes ((B,), h.shape).
    """
    primal = h.detach()
    q_unit = _normalize_batch(q.detach(), eps=eps)

    _, w = torch.func.jvp(step_fn, (primal,), (q_unit,))
    sigma_hat = w.flatten(1).norm(dim=1)

    _, vjp_fn = torch.func.vjp(step_fn, primal)
    (jt_w,) = vjp_fn(w.detach())
    q_next = _normalize_batch(jt_w.detach(), eps=eps)
    return sigma_hat, q_next


def finite_difference_jvp(
    step_fn: Callable[[Tensor], Tensor],
    h: Tensor,
    h_next: Tensor,
    tangent: Tensor,
    step_size: float = 1e-3,
    eps: float = 1e-6,
) -> Tensor:
    """Hardware-friendly forward finite-difference directional derivative proxy.

    Approximates || J_h u_hat ||_2 via || (F(h + eta * u_hat) - h_next) / eta ||_2,
    reusing the already-computed h_next = F(h) at exactly 1x forward cost.
    Useful when fused attention kernels lack native forward-mode JVP rules.
    """
    with torch.no_grad():
        u_hat = _normalize_batch(tangent.detach(), eps=eps)
        h_pert = step_fn(h.detach() + step_size * u_hat)
        approx_jvp = (h_pert - h_next.detach()) / step_size
        return approx_jvp.flatten(1).norm(dim=1)


def residual_jacobian_jvp(
    step_fn: Callable[[Tensor], Tensor],
    h: Tensor,
    delta_h: Tensor,
    detach_inputs: bool = True,
    per_token: bool = False,
    eps: float = 1e-6,
) -> Tuple[Tensor, Tensor]:
    """v0.2 Identity-Free Residual-Operator Sensitivity (1-JVP).

    For a residual block F(h) = h + G(h), J_F = I + J_G, so subtracting the unit
    tangent u_hat from J_F u_hat isolates the pure update Jacobian J_G u_hat:
      w_G      = JVP(F, h, u_hat) - u_hat  ==  J_G u_hat
      kappa_G  = || w_G ||_2               (identity-free update sensitivity >= 0)
      rho_G    = <u_hat, w_G>              (signed Rayleigh contraction: <0 damping, >0 expanding)

    When per_token=True on 3D (B, L, d) tensors, normalizes each token tangent
    independently along dim=-1 so causal models experience zero future leakage.

    Returns:
        (kappa_g, rayleigh_g), each of shape (B,) or (B, L) if per_token=True.
    """
    primal = h.detach() if detach_inputs else h
    d_in = delta_h.detach() if detach_inputs else delta_h

    if per_token and primal.ndim == 3:
        u_hat = d_in / d_in.norm(dim=-1, keepdim=True).clamp_min(eps)
        _, jvp_f = torch.func.jvp(step_fn, (primal,), (u_hat,))
        w_g = jvp_f - u_hat
        kappa_g = w_g.norm(dim=-1)
        rayleigh_g = (u_hat * w_g).sum(dim=-1)
        return kappa_g, rayleigh_g

    u_hat = _normalize_batch(d_in, eps=eps)
    _, jvp_f = torch.func.jvp(step_fn, (primal,), (u_hat,))
    w_g = jvp_f - u_hat
    kappa_g = w_g.flatten(1).norm(dim=1)
    rayleigh_g = (u_hat.flatten(1) * w_g.flatten(1)).sum(dim=1)
    return kappa_g, rayleigh_g


def residual_jacobian_fd(
    step_fn: Callable[[Tensor], Tensor],
    h: Tensor,
    h_next: Tensor,
    delta_h: Tensor,
    step_size: float = 1e-3,
    per_token: bool = False,
    eps: float = 1e-6,
) -> Tuple[Tensor, Tensor]:
    """v0.2 Hardware-Friendly Finite-Difference Residual-Operator Sensitivity.

    Computes (kappa_G, rho_G) for J_G = J_F - I using a single perturbed forward
    pass reusing h_next = F(h). Preserves strict causality when per_token=True.
    """
    with torch.no_grad():
        d_det = delta_h.detach()
        if per_token and h.ndim == 3:
            u_hat = d_det / d_det.norm(dim=-1, keepdim=True).clamp_min(eps)
            h_pert = step_fn(h.detach() + step_size * u_hat)
            w_f = (h_pert - h_next.detach()) / step_size
            w_g = w_f - u_hat
            kappa_g = w_g.norm(dim=-1)
            rayleigh_g = (u_hat * w_g).sum(dim=-1)
            return kappa_g, rayleigh_g

        u_hat = _normalize_batch(d_det, eps=eps)
        h_pert = step_fn(h.detach() + step_size * u_hat)
        w_f = (h_pert - h_next.detach()) / step_size
        w_g = w_f - u_hat
        kappa_g = w_g.flatten(1).norm(dim=1)
        rayleigh_g = (u_hat.flatten(1) * w_g.flatten(1)).sum(dim=1)
        return kappa_g, rayleigh_g


def residual_jacobian_direct_fd(
    residual_fn: Callable[[Tensor], Tensor],
    h: Tensor,
    delta_h: Tensor,
    step_size: float = 5e-4,
    per_token: bool = False,
    eps: float = 1e-6,
) -> Tuple[Tensor, Tensor]:
    """Zero-cancellation direct-G finite-difference residual-operator sensitivity.

    Evaluates w_G = (G(h + eta * u_hat) - G(h)) / eta directly on the residual
    update operator G(h) = F(h) - h (reusing delta_h = G(h)), completely avoiding
    fp32 catastrophic cancellation from adding and subtracting the skip identity h.

    Uses a scale-aware perturbation eta = step_size * max(1, ||h||_2) (per-token
    along dim=-1 when per_token=True, preserving strict causality) so relative
    perturbation stays cleanly above fp32 machine epsilon even when ||h|| >> 1 and
    kappa_G << 0.1.

    Returns:
        (kappa_g, rayleigh_g), each of shape (B,) or (B, L) if per_token=True.
    """
    with torch.no_grad():
        h_det = h.detach()
        g0 = delta_h.detach()
        if per_token and h_det.ndim == 3:
            u_hat = g0 / g0.norm(dim=-1, keepdim=True).clamp_min(eps)
            # Uniform scalar step_size across sequence positions preserves exact
            # cross-token directional Jacobian weighting and strict causality.
            g_pert = residual_fn(h_det + step_size * u_hat)
            w_g = (g_pert - g0) / step_size
            kappa_g = w_g.norm(dim=-1)
            rayleigh_g = (u_hat * w_g).sum(dim=-1)
            return kappa_g, rayleigh_g

        u_hat = _normalize_batch(g0, eps=eps)
        h_norm = h_det.flatten(1).norm(dim=1).clamp_min(1.0)
        eta = (step_size * h_norm).view(-1, *([1] * (h_det.ndim - 1)))
        g_pert = residual_fn(h_det + eta * u_hat)
        w_g = (g_pert - g0) / eta
        kappa_g = w_g.flatten(1).norm(dim=1)
        rayleigh_g = (u_hat.flatten(1) * w_g.flatten(1)).sum(dim=1)
        return kappa_g, rayleigh_g
