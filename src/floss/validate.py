"""Correctness metrics and certification for Floquet eigen-systems.

The monodromy residual ``max_k || U @ Phi_k - exp(-i qe_k T) Phi_k ||`` is the
workhorse: it needs no eigenpair matching and simultaneously catches a wrong
propagator, wrong modes, and wrong sign/orientation conventions. A residual of
``r`` is a backward-error certificate — the computed eigen-system is exact for
some matrix within ``r`` of the reference propagator.
"""

from __future__ import annotations

import numpy as np


def fold(qe, omega: float):
    """Fold quasienergies into the first Brillouin zone [-omega/2, omega/2)."""
    return (np.asarray(qe) + omega / 2) % omega - omega / 2


def circular_distance(qa, qb, omega: float):
    """Elementwise distance between quasienergies on the circle of size omega."""
    d = np.abs(fold(qa, omega) - fold(qb, omega))
    return np.minimum(d, omega - d)


def qe_agreement(qa, qb, omega: float) -> float:
    """Max circular distance between two quasienergy sets, sorted per point."""
    qa = np.sort(fold(np.asarray(qa), omega), axis=-1)
    qb = np.sort(fold(np.asarray(qb), omega), axis=-1)
    return float(np.max(circular_distance(qa, qb, omega)))


def monodromy_residual(U, qe, modes, T: float) -> float:
    """Max residual || U Phi_k - exp(-i qe_k T) Phi_k || over batch and modes."""
    U, qe, modes = np.asarray(U), np.asarray(qe), np.asarray(modes)
    lam = np.exp(-1j * qe * T)
    res = U @ modes - modes * lam[..., None, :]
    return float(np.max(np.linalg.norm(res, axis=-2)))


def calibrate(U, qe, modes, T: float):
    """Normalize per-package conventions to ``U Phi = exp(-i qe T) Phi`` with
    modes as columns: tries eigenvector orientation (as-given vs transposed)
    and quasienergy sign, returns ``(qe, modes, residual)`` for the best."""
    modes = np.asarray(modes)
    best = None
    for q in (np.asarray(qe), -np.asarray(qe)):
        for m in (modes, np.swapaxes(modes, -1, -2)):
            r = monodromy_residual(U, q, m, T)
            if best is None or r < best[2]:
                best = (q, m, r)
    return best


def unitarity_defect(U) -> float:
    """Max deviation of U from unitarity, ``max |U U^dag - I|``."""
    U = np.asarray(U)
    eye = np.eye(U.shape[-1])
    return float(np.max(np.abs(U @ np.conj(np.swapaxes(U, -1, -2)) - eye)))
