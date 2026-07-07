"""Folded (dressed) Sambe backend: one Hermitian eigensolve, no ODE.

The naive extended-space (Sambe/Shirley) operator with quasienergy-window
eigenpair selection needs the Fourier truncation M to exceed the *spectral
spread* of H0 in units of omega — infeasible for stiff spectra. Folding each
level into the first zone via the integer gauge ``|k> -> exp(i r_k w t)|k>``
(``r_k = round(E_k / w)``) moves the energies to ``[-w/2, w/2)`` and shifts
each coupling to a small block offset ``+-r_j + (r_k - r_l)``, restoring
M ~ drive-width. Same spectrum modulo omega; modes at t = 0 are unchanged
(the gauge phase is unity there).

This backend wins for weak drives (small M) and for micromotion-dense output
(the eigenvector *is* the Fourier stack); at strong drive it loses to the
IP-ODE backend by orders of magnitude — see the method auto-selection.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from . import validate

__all__ = ["sambe_K", "solve_point", "solve_batch"]


def sambe_K(E, amps, ratios, phases, Vs, M: int, omega: float, cdtype):
    """Folded quasienergy operator, dim (2M+1) D, ordered (m, level).

    Eigenproblem rows: ``(Et_k - m w) u_m[k] + sum_{j,s} (amp_j/2) e^{i s phi_j}
    V_j[k,l] u_{m + s r_j + r_k - r_l}[l] = eps u_m[k]`` with s = +-1.
    """
    D = E.shape[0]
    r = np.round(E / omega).astype(np.int64)
    Et = E - r * omega
    nb = 2 * M + 1
    ms = np.arange(-M, M + 1)
    K = np.zeros((nb * D, nb * D), dtype=np.complex128)
    K[np.arange(nb * D), np.arange(nb * D)] = (Et[None, :] - ms[:, None] * omega).reshape(-1)
    for j in range(len(Vs)):
        V = np.asarray(Vs[j])
        rows, cols = np.nonzero(V)
        for k, l in zip(rows, cols):
            for s in (+1, -1):
                q = s * int(ratios[j]) + int(r[k] - r[l])
                c = (amps[j] / 2.0) * np.exp(1j * s * phases[j]) * V[k, l]
                for m in ms:
                    mq = m + q
                    if -M <= mq <= M:
                        K[(m + M) * D + k, (mq + M) * D + l] += c
    herm_defect = np.max(np.abs(K - K.conj().T))
    if herm_defect > 1e-12 * max(1.0, float(np.max(np.abs(K)))):
        raise AssertionError("Sambe operator not Hermitian — offset pairing bug")
    return jnp.asarray(K, dtype=cdtype), r


def solve_point(E, amps, ratios, phases, Vs, M: int, omega: float, cdtype):
    """One batch point. Returns (qe (D,), modes (D, D), u_m (2M+1, D, D), ok)."""
    D = E.shape[0]
    K, _ = sambe_K(E, amps, ratios, phases, Vs, M, omega, cdtype)
    evals, evecs = jnp.linalg.eigh(K)
    evals = np.asarray(evals, dtype=np.float64)
    evecs = np.asarray(evecs, dtype=np.complex128)
    mask = (evals > -omega / 2) & (evals <= omega / 2)
    ok = int(mask.sum()) == D
    if ok:
        idx = np.where(mask)[0]
    else:  # truncation-edge fallback: strongest m=0-block weight
        w0 = np.linalg.norm(evecs.reshape(2 * M + 1, D, -1)[M], axis=0)
        idx = np.sort(np.argsort(w0)[-D:])
    qe = validate.fold(evals[idx], omega)
    u = evecs[:, idx].reshape(2 * M + 1, D, D)
    modes = u.sum(axis=0)
    nrm = np.linalg.norm(modes, axis=0, keepdims=True)
    modes = modes / np.where(nrm == 0, 1.0, nrm)
    return qe, modes, u, ok


def solve_batch(E, T, amps, ratios, phases, Vs, *, cdtype, M="auto", qe_gate=1e-9, m_schedule=(8, 12, 16, 24, 32, 48, 64)):
    """Batched folded-Sambe solve with per-batch M auto-convergence.

    ``E (B, D)``, ``T (B,)``, ``amps/ratios/phases (J, B)``. When ``M='auto'``,
    M is raised through ``m_schedule`` until the max quasienergy drift between
    successive levels falls below ``qe_gate`` and the window count is D
    everywhere; the converged M is shared batch-wide.
    """
    B, D = E.shape
    omegas = 2 * np.pi / np.asarray(T)

    def run(M_use):
        qe = np.empty((B, D))
        modes = np.empty((B, D, D), dtype=np.complex128)
        ums = []
        all_ok = True
        for b in range(B):
            qe[b], modes[b], u, ok = solve_point(
                E[b], amps[:, b], ratios[:, b], phases[:, b], Vs, M_use, float(omegas[b]), cdtype
            )
            ums.append(u)
            all_ok &= ok
        return qe, modes, ums, all_ok

    if M != "auto":
        qe, modes, ums, ok = run(int(M))
        return qe, modes, ums, int(M), ok

    prev = None
    for M_use in m_schedule:
        qe, modes, ums, ok = run(M_use)
        if prev is not None and ok:
            drift = max(
                validate.qe_agreement(prev[b], qe[b], float(omegas[b])) for b in range(B)
            )
            if drift < qe_gate:
                return qe, modes, ums, M_use, True
        prev = qe
    return qe, modes, ums, m_schedule[-1], False
