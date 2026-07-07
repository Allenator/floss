"""Top-level solve orchestration: batching, chunking, method and precision policy."""

from __future__ import annotations

import numpy as np

import jax
import jax.numpy as jnp

from . import cayley, ipode, sambe, validate
from .precision import PrecisionPlan, resolve_precision
from .result import FloquetResult, SolveInfo
from .system import System

__all__ = ["floquet"]

_KREG = 10  # live (D, D) buffers per point in the adaptive stepper (hot-set rule)


@jax.jit
def _eig_stage(U, T):
    """Batched Cayley eig + BZ fold + per-point monodromy residual, on device."""
    theta, phi = cayley.unitary_eig_theta(U)
    Tc = T[:, None]
    omega = 2 * jnp.pi / Tc
    qe = (-theta / Tc + omega / 2) % omega - omega / 2
    lam = jnp.exp(-1j * qe * Tc)
    resid = jnp.max(jnp.linalg.norm(U @ phi - phi * lam[:, None, :].astype(U.dtype), axis=-2), axis=-1)
    return qe, phi, resid


def _memory_budget(max_memory) -> float:
    if isinstance(max_memory, (int, float)):
        return float(max_memory)
    try:  # 'auto': half of the accelerator's memory limit, if known
        stats = jax.devices()[0].memory_stats()
        if stats and "bytes_limit" in stats:
            return 0.5 * stats["bytes_limit"]
    except Exception:
        pass
    return 4e9  # CPU / unknown-backend fallback


def _estimate_M(system: System) -> int:
    """Crude Fourier-content estimate: coupling strength per rung over omega."""
    est = 0.0
    for j, d in enumerate(system.drives):
        amp = float(np.max(np.abs(np.asarray(d.amp))))
        wmin = float(np.min(np.asarray(d.omega)))
        vmax = float(np.max(np.abs(system.drive_V(j))))
        est = max(est, amp * vmax / wmin)
    return int(np.ceil(2 + 3 * est))


def floquet(
    system: System,
    *,
    rtol: float = 1e-8,
    atol: float | None = None,
    precision="auto",
    method: str = "auto",
    certify: bool = False,
    max_memory="auto",
    store_propagator: bool = False,
    store_micromotion: bool = False,
    sambe_M="auto",
) -> FloquetResult:
    """Compute Floquet quasienergies and modes for a periodically driven system.

    Returns a :class:`floss.FloquetResult` with batch shape equal to the
    broadcast of the system's energy and drive-parameter batch axes.
    """
    atol = rtol if atol is None else atol
    batch_shape, Eb, amps, ratios, phases, omega_base, T = system.resolve_batch()
    D = system.dim
    B = int(np.prod(batch_shape, dtype=np.int64)) if batch_shape else 1

    # flatten batch
    Ef = np.ascontiguousarray(Eb.reshape(B, D))
    Tf = np.ascontiguousarray(np.broadcast_to(T, batch_shape).reshape(B))
    ampsf = amps.reshape(len(system.drives), B)
    ratiosf = ratios.reshape(len(system.drives), B).astype(np.float64)
    phasesf = phases.reshape(len(system.drives), B)
    Vs = np.stack([system.drive_V(j) for j in range(len(system.drives))]).astype(np.complex128)

    plan: PrecisionPlan = resolve_precision(precision, rtol, D)
    if plan.emulated_bits is not None and not certify:
        raise ValueError(
            "the emulated-FP64 tier requires certify=True: every (bits, D) configuration "
            "must pass the fingerprint gate against a native solve before use"
        )

    if method == "auto":
        # dense-Sambe vs IP-ODE flop breakeven sits near M ~ 9; choose Sambe
        # only comfortably below it (its M auto-convergence can still climb)
        method = "sambe" if _estimate_M(system) <= 6 else "ipode"
    if method not in ("ipode", "sambe"):
        raise ValueError(f"unknown method {method!r}")

    info = SolveInfo(method=method, precision=plan.label, rtol=rtol)
    micromotion = None

    if method == "ipode":
        bytes_per_point = _KREG * D * D * np.dtype(np.complex128 if plan.cdtype == jnp.complex128 else np.complex64).itemsize
        chunk = max(1, int(_memory_budget(max_memory) // max(bytes_per_point, 1)))
        qe_parts, mode_parts, resid_parts, step_parts, U_parts = [], [], [], [], []
        keep_U = store_propagator or certify
        for a in range(0, B, chunk):
            b = min(a + chunk, B)
            U, steps = ipode.solve_monodromy(
                jnp.asarray(Ef[a:b]), jnp.asarray(Tf[a:b]),
                jnp.asarray(ampsf[:, a:b]), jnp.asarray(ratiosf[:, a:b]), jnp.asarray(phasesf[:, a:b]),
                Vs, cdtype=plan.cdtype, rtol=rtol, atol=atol, emul_bits=plan.emulated_bits,
            )
            # eig stage stays on device: Cayley + fold + per-point residual
            qe_j, phi_j, resid_j = _eig_stage(U, jnp.asarray(Tf[a:b]))
            qe_parts.append(np.asarray(qe_j, dtype=np.float64))
            mode_parts.append(np.asarray(phi_j, dtype=np.complex128))
            resid_parts.append(np.asarray(resid_j, dtype=np.float64))
            step_parts.append(np.asarray(steps))
            if keep_U:
                U_parts.append(np.asarray(U, dtype=np.complex128))
        info.steps = np.concatenate(step_parts).reshape(batch_shape) if batch_shape else np.concatenate(step_parts)
        qe = np.concatenate(qe_parts)
        modes = np.concatenate(mode_parts)
        resid = np.concatenate(resid_parts)
        Uf = np.concatenate(U_parts) if keep_U else None
        # per-point robust (phase-shifted) retries only where the residual fails
        retry_gate = max(1e3 * rtol, 1e-9)
        bad = np.nonzero(resid > retry_gate)[0]
        if bad.size and Uf is None:
            info.warnings.append(
                f"{bad.size} point(s) exceeded the Cayley residual gate ({retry_gate:g}) and could not be "
                "retried (propagators not kept); re-run with store_propagator=True or certify=True"
            )
        for i in bad if Uf is not None else []:
            qe[i], modes[i], resid_i = cayley.unitary_eig_robust(Uf[i], float(Tf[i]))
            resid[i] = resid_i
        info.residual = float(np.max(resid))
        if store_micromotion:
            micromotion = _ipode_micromotion(system, Ef, Tf, ampsf, ratiosf, phasesf, Vs, plan, rtol, atol, qe, modes, batch_shape)
    else:
        qe, modes, ums, M_used, converged = sambe.solve_batch(
            Ef, Tf, ampsf, ratiosf.astype(np.int64), phasesf, Vs,
            cdtype=plan.cdtype, M=sambe_M, qe_gate=max(rtol, 1e-10),
        )
        info.sambe_M = M_used
        if not converged:
            info.warnings.append(
                f"Sambe truncation did not converge by M={M_used}; treat results as suspect "
                "(strong drive — prefer method='ipode')"
            )
        Uf = None
        if store_micromotion:
            micromotion = _sambe_micromotion(Ef, Tf, ums, qe, batch_shape)

    # rotate modes back to the user's basis if a dense H0 frame is active
    if system.frame is not None:
        modes = np.einsum("kl,...lm->...km", system.frame, modes)

    # near-degeneracy warning (mode identity, not quasienergy accuracy)
    omegas = 2 * np.pi / Tf
    for i in range(min(B, 1024)):
        s = np.sort(validate.fold(qe[i], float(omegas[i])))
        gaps = np.diff(np.concatenate([s, [s[0] + omegas[i]]]))
        if np.min(gaps) < 1e-9 * omegas[i]:
            info.warnings.append("near-degenerate quasienergies detected: individual mode identity is ill-conditioned (subspaces remain well-defined)")
            break

    if certify:
        info.certificate = _certify(system, Ef, Tf, ampsf, ratiosf, phasesf, Vs, qe, modes, rtol)
        if plan.emulated_bits is not None:
            # fingerprint = ratio test against a native solve at the SAME rtol:
            # at loose tolerances the absolute certificate measures integrator
            # error, which emulation shares; corruption shows as a large ratio.
            native_cert = _native_reference_certificate(
                system, Ef, Tf, ampsf, ratiosf, phasesf, Vs, rtol, atol
            )
            gate = max(3.0 * native_cert, 1e3 * rtol)
            if info.certificate > gate:
                raise RuntimeError(
                    f"emulated-tier fingerprint gate FAILED: certificate {info.certificate:.2e} vs "
                    f"native-reference {native_cert:.2e} (gate {gate:.2e}) — do not use these results "
                    "(known silent-corruption regimes exist; fall back to precision='c128')"
                )
            info.warnings.append(
                f"emulated fingerprint: certificate {info.certificate:.2e} vs native {native_cert:.2e} (pass)"
            )

    qe = qe.reshape(*batch_shape, D)
    modes = modes.reshape(*batch_shape, D, D)
    Uout = Uf.reshape(*batch_shape, D, D) if (store_propagator and Uf is not None) else None
    return FloquetResult(quasienergies=qe, modes=modes, T=Tf.reshape(batch_shape), info=info, U=Uout, _micromotion=micromotion)


def _native_reference_certificate(system, Ef, Tf, ampsf, ratiosf, phasesf, Vs, rtol, atol):
    """Certificate of a *native* same-rtol solve on the first point — the
    baseline the emulated fingerprint ratio-tests against."""
    U, _ = ipode.solve_monodromy(
        jnp.asarray(Ef[:1]), jnp.asarray(Tf[:1]),
        jnp.asarray(ampsf[:, :1]), jnp.asarray(ratiosf[:, :1]), jnp.asarray(phasesf[:, :1]),
        Vs, cdtype=jnp.complex128, rtol=rtol, atol=atol,
    )
    qe_n, phi_n, _ = _eig_stage(U, jnp.asarray(Tf[:1]))
    qe_n = np.asarray(qe_n, dtype=np.float64)
    phi_n = np.asarray(phi_n, dtype=np.complex128)
    U_ref, _ = ipode.solve_monodromy(
        jnp.asarray(Ef[:1]), jnp.asarray(Tf[:1]),
        jnp.asarray(ampsf[:, :1]), jnp.asarray(ratiosf[:, :1]), jnp.asarray(phasesf[:, :1]),
        Vs, cdtype=jnp.complex128, rtol=rtol / 100, atol=rtol / 100,
    )
    return validate.monodromy_residual(np.asarray(U_ref)[0], qe_n[0], phi_n[0], float(Tf[0]))


def _certify(system, Ef, Tf, ampsf, ratiosf, phasesf, Vs, qe, modes, rtol, npoints=2):
    """Independent check: re-solve a few points in c128 at rtol/100 and return
    the worst monodromy residual of the *returned* eigen-system against it."""
    B = Ef.shape[0]
    picks = sorted(set([0, B - 1]))[:npoints]
    modes_eig = modes
    if system.frame is not None:  # compare in the diagonal frame
        modes_eig = np.einsum("lk,...lm->...km", system.frame.conj(), modes)
    worst = 0.0
    for i in picks:
        U_ref, _ = ipode.solve_monodromy(
            jnp.asarray(Ef[i : i + 1]), jnp.asarray(Tf[i : i + 1]),
            jnp.asarray(ampsf[:, i : i + 1]), jnp.asarray(ratiosf[:, i : i + 1]), jnp.asarray(phasesf[:, i : i + 1]),
            Vs, cdtype=jnp.complex128, rtol=rtol / 100, atol=rtol / 100,
        )
        worst = max(worst, validate.monodromy_residual(np.asarray(U_ref)[0], qe[i], modes_eig[i], float(Tf[i])))
    return worst


def _ipode_micromotion(system, Ef, Tf, ampsf, ratiosf, phasesf, Vs, plan, rtol, atol, qe, modes, batch_shape):
    B, D = Ef.shape

    def evaluate(ts):
        out = np.empty((B, len(ts), D, D), dtype=np.complex128)
        for i in range(B):  # per-point: scaled save times differ across the batch
            s = np.unique(np.mod(ts / Tf[i], 1.0))
            s = np.where(s == 0.0, 1e-12, s)
            Ut, _ = ipode.solve_propagators(
                jnp.asarray(Ef[i : i + 1]), jnp.asarray(Tf[i : i + 1]),
                jnp.asarray(ampsf[:, i : i + 1]), jnp.asarray(ratiosf[:, i : i + 1]), jnp.asarray(phasesf[:, i : i + 1]),
                Vs, list(s), cdtype=plan.cdtype, rtol=rtol, atol=atol,
            )
            Ut = np.asarray(Ut, dtype=np.complex128)[0]
            for si, tval in enumerate(np.mod(ts / Tf[i], 1.0)):
                k = int(np.searchsorted(s, tval if tval != 0.0 else 1e-12))
                k = min(k, len(s) - 1)
                phase = np.exp(1j * qe[i] * (tval * Tf[i]))
                out[i, si] = (Ut[k] @ modes[i]) * phase[None, :]
        return out.reshape(*batch_shape, len(ts), D, D)

    return evaluate


def _sambe_micromotion(Ef, Tf, ums, qe, batch_shape):
    B, D = Ef.shape

    def evaluate(ts):
        out = np.empty((B, len(ts), D, D), dtype=np.complex128)
        for i in range(B):
            omega = 2 * np.pi / Tf[i]
            r = np.round(Ef[i] / omega).astype(np.int64)
            u = ums[i]  # (2M+1, D, D)
            M = (u.shape[0] - 1) // 2
            ms = np.arange(-M, M + 1)
            for si, tval in enumerate(ts):
                ph_m = np.exp(-1j * ms * omega * tval)  # (2M+1,)
                chi = np.tensordot(ph_m, u, axes=(0, 0))  # (D, D)
                out[i, si] = np.exp(-1j * r * omega * tval)[:, None] * chi
        return out.reshape(*batch_shape, len(ts), D, D)

    return evaluate
