"""Structured eigensolver for the (unitary) monodromy matrix.

For unitary ``U~ = exp(-i alpha) U`` the Cayley transform
``K = i (I - U~)(I + U~)^{-1}`` is Hermitian, so one batched linear solve plus
a batched Hermitian ``eigh`` replaces the general non-Hermitian ``eig`` — which
has no batched implementation in any vendor library and no eigenvector
autodiff in JAX. Eigenvalues map back via ``theta = alpha + 2 arctan(tau)``;
``arctan`` compresses the large-``tau`` errors near the pole, and the pole
itself (an eigenvalue at ``theta = alpha + pi``) costs only a mild
``kappa(I + U~) ~ D / pi`` for a spectrum dense on the circle. Robustness is a
residual-checked retry over a few phase shifts.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from . import validate

__all__ = ["unitary_eig", "unitary_eig_robust"]


def unitary_eig_theta(U, alpha: float = 0.0):
    """Eigen-angles and vectors of unitary U (..., D, D); pure JAX.

    Returns ``(theta, modes)`` with eigenvalues ``exp(i theta)`` — quasienergy
    folding is left to the caller (the period may be batched).
    """
    D = U.shape[-1]
    Ut = jnp.exp(jnp.asarray(-1j * alpha, dtype=U.dtype)) * U
    eye = jnp.eye(D, dtype=U.dtype)
    K = 1j * jnp.linalg.solve(eye + Ut, eye - Ut)
    K = 0.5 * (K + jnp.conj(jnp.swapaxes(K, -1, -2)))
    tau, phi = jnp.linalg.eigh(K)
    theta = alpha + 2.0 * jnp.arctan(tau)
    return theta, phi


def unitary_eig(U, T: float, alpha: float = 0.0):
    """Eigendecomposition of unitary U (..., D, D); pure JAX (jit/vmap/grad-safe).

    Returns ``(qe, modes)``: quasienergies folded to the first Brillouin zone
    with the convention ``U Phi = exp(-i qe T) Phi``, and orthonormal
    eigenvector columns.
    """
    theta, phi = unitary_eig_theta(U, alpha)
    omega = 2.0 * jnp.pi / T
    qe = (-theta / T + omega / 2) % omega - omega / 2
    return qe, phi


def unitary_eig_robust(U, T: float, tol: float | None = None, alphas=(0.0, 0.9, 2.23, 3.7)):
    """Numpy-side wrapper with a residual-checked retry over phase shifts.

    Returns ``(qe, modes, residual)`` for the best alpha.
    """
    U = np.asarray(U)
    if tol is None:
        tol = 1e-8 if U.dtype == np.complex128 else 1e-3
    best = None
    for a in alphas:
        qe, phi = unitary_eig(jnp.asarray(U), T, alpha=a)
        qe, phi = np.asarray(qe), np.asarray(phi)
        res = validate.monodromy_residual(U, qe, phi, T)
        if best is None or res < best[2]:
            best = (qe, phi, res)
        if res < tol:
            break
    return best
