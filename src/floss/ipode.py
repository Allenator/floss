"""Interaction-picture propagation of the one-period propagator.

The lab-frame integrator wastes its steps resolving the analytically-known
phases of the static spectrum. Factoring ``U(t) = exp(-i H0 t) W(t)`` leaves

    dW/dt = -i * sum_j f_j(t) * (V_j o exp(i Omega t)) * W,

with ``Omega_kl = E_k - E_l`` an elementwise phase mask — the integrator then
tracks only drive-induced transitions (step counts drop by orders of magnitude
for stiff spectra) and single precision becomes viable (the large phases are
applied analytically at the end, to ulp accuracy).

Integration runs in scaled time ``s = t / T`` so a *batch of drive frequencies*
(different periods) becomes a batch of coefficients under one ``vmap`` — the
period enters only as a scalar multiplier and inside the phase arguments.

Phase masks are always evaluated in float64 and cast to the working precision:
float32 argument reduction loses ~1e-4 rad on arguments of ~1e3 and would
silently dominate the error budget.
"""

from __future__ import annotations

from functools import lru_cache

import diffrax
import jax
import jax.numpy as jnp

__all__ = ["solve_monodromy", "solve_propagators"]

_TWO_PI = 2.0 * jnp.pi


def _solve_one(E, T, amps, ratios, phases, Vs, J, cdtype, rtol, atol, max_steps, save_s, emul_bits=None):
    D = E.shape[-1]
    if emul_bits is None:
        mm = lambda x, y: x @ y
    else:
        from . import _emul

        mm = _emul.matmul

    def rhs(s, W, args):
        E_, T_, amps_, ratios_, phases_, Vs_ = args
        Om = E_[:, None] - E_[None, :]
        mask = jnp.exp(1j * (Om * (T_ * s)))  # float64 phases
        acc = jnp.zeros_like(W)
        for j in range(J):
            f = amps_[j] * jnp.cos(_TWO_PI * ratios_[j] * s + phases_[j])
            coeff = (-1j * T_ * f).astype(cdtype)
            Vt = (Vs_[j] * mask).astype(cdtype)
            acc = acc + coeff * mm(Vt, W)
        return acc

    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        diffrax.Tsit5(),
        t0=0.0,
        t1=1.0,
        dt0=1e-3,
        y0=jnp.eye(D, dtype=cdtype),
        args=(E, T, amps, ratios, phases, Vs),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
        saveat=diffrax.SaveAt(ts=jnp.asarray(save_s)) if save_s is not None else diffrax.SaveAt(t1=True),
        max_steps=max_steps,
    )
    W = sol.ys  # (S_save, D, D)
    stats = sol.stats.get("num_accepted_steps", sol.stats.get("num_steps"))
    # analytic frame factor, float64 phases, applied per saved time
    ts = jnp.asarray(save_s) if save_s is not None else jnp.ones((1,))
    frame = jnp.exp(-1j * E[None, :] * (T * ts)[:, None]).astype(cdtype)  # (S_save, D)
    U = frame[:, :, None] * W
    return U, stats


@lru_cache(maxsize=128)
def _monodromy_solver(J, cdtype_name, rtol, atol, max_steps, save_s, emul_bits):
    """Compiled batched solver, cached on static configuration. Vs is a traced
    argument so re-solves with new drive operators or parameter values reuse
    the compilation (shapes permitting)."""
    cdtype = {"complex64": jnp.complex64, "complex128": jnp.complex128}[cdtype_name]

    def one(E1, T1, a1, r1, p1, Vs):
        U, steps = _solve_one(E1, T1, a1, r1, p1, Vs, J, cdtype, rtol, atol, max_steps, save_s, emul_bits)
        return (U[0] if save_s is None else U), steps

    return jax.jit(jax.vmap(one, in_axes=(0, 0, 1, 1, 1, None)))


def _cdtype_name(cdtype):
    return "complex64" if cdtype == jnp.complex64 else "complex128"


def solve_monodromy(E, T, amps, ratios, phases, Vs, *, cdtype, rtol, atol, max_steps=1_000_000, emul_bits=None):
    """Batched U(T). Leading batch axis on E (B, D), T (B,), amps/ratios/phases (J, B).

    Returns ``(U (B, D, D), steps (B,))``.
    """
    Vs = jnp.asarray(Vs)
    if emul_bits is not None:
        from . import _emul

        _emul._ensure(emul_bits)
    fn = _monodromy_solver(
        int(Vs.shape[0]), _cdtype_name(cdtype), float(rtol), float(atol), int(max_steps), None,
        None if emul_bits is None else int(emul_bits),
    )
    return fn(E, T, amps, ratios, phases, Vs)


def solve_propagators(E, T, amps, ratios, phases, Vs, save_s, *, cdtype, rtol, atol, max_steps=1_000_000):
    """Batched U(t) at scaled times ``save_s`` (fractions of the period).

    Returns ``(U (B, S, D, D), steps (B,))`` — used for micromotion.
    """
    Vs = jnp.asarray(Vs)
    fn = _monodromy_solver(
        int(Vs.shape[0]), _cdtype_name(cdtype), float(rtol), float(atol), int(max_steps),
        tuple(float(s) for s in save_s), None,
    )
    return fn(E, T, amps, ratios, phases, Vs)
