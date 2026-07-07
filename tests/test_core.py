import numpy as np
import pytest

import floss
from floss import validate

from conftest import scipy_reference


def _gates(precision):
    return (1e-6, 1e-5) if precision == "c128" else (5e-5, 5e-4)


@pytest.mark.parametrize("precision", ["c128", "c64"])
def test_single_drive_matches_scipy(kerr64, precision):
    E, V = kerr64
    T = 2 * np.pi
    rtol = 1e-10 if precision == "c128" else 1e-6
    sys_ = floss.System(E=E, drives=[floss.CosDrive(V, amp=0.3, omega=1.0)])
    res = floss.floquet(sys_, rtol=rtol, precision=precision, method="ipode", store_propagator=True)

    Uref = scipy_reference(E, [V], [0.3], [1.0], [0.0], T)
    lam = np.linalg.eigvals(Uref)
    qe_ref = -np.angle(lam) / T

    qtol, rtol_gate = _gates(precision)
    assert validate.qe_agreement(qe_ref, res.quasienergies, 1.0) < qtol
    assert validate.monodromy_residual(Uref, res.quasienergies, res.modes, T) < rtol_gate
    assert validate.unitarity_defect(res.U) < rtol_gate


def test_multi_drive_matches_scipy(kerr64):
    E, V = kerr64
    V2 = np.diag(np.arange(len(E)).astype(float))  # commensurate second harmonic
    T = 2 * np.pi
    sys_ = floss.System(
        E=E,
        drives=[
            floss.CosDrive(V, amp=0.3, omega=1.0),
            floss.CosDrive(V2, amp=0.05, omega=2.0, phase=0.4),
        ],
    )
    res = floss.floquet(sys_, rtol=1e-10, precision="c128")
    Uref = scipy_reference(E, [V, V2], [0.3, 0.05], [1.0, 2.0], [0.0, 0.4], T)
    assert validate.monodromy_residual(Uref, res.quasienergies, res.modes, T) < 1e-5
    lam = np.linalg.eigvals(Uref)
    assert validate.qe_agreement(-np.angle(lam) / T, res.quasienergies, 1.0) < 1e-6


def test_dense_h0_returns_modes_in_original_basis(kerr64):
    E, V = kerr64
    rng = np.random.default_rng(0)
    A = rng.standard_normal((len(E), len(E))) + 1j * rng.standard_normal((len(E), len(E)))
    Q, _ = np.linalg.qr(A)
    H0 = Q @ np.diag(E) @ Q.conj().T
    Vrot = Q @ V @ Q.conj().T
    T = 2 * np.pi
    sys_ = floss.System(H0=H0, drives=[floss.CosDrive(Vrot, amp=0.3, omega=1.0)])
    res = floss.floquet(sys_, rtol=1e-10, precision="c128")
    Uref = scipy_reference(np.zeros(1), [], [], [], [], T) if False else None
    # scipy reference directly in the original (rotated) basis
    D = len(E)

    def rhs_full(t, y):
        H = H0 + 0.3 * np.cos(t) * Vrot
        return (-1j * (H @ y.reshape(D, D))).ravel()

    from scipy.integrate import solve_ivp

    sol = solve_ivp(rhs_full, (0, T), np.eye(D, dtype=np.complex128).ravel(), method="DOP853", rtol=1e-12, atol=1e-12)
    Uref = sol.y[:, -1].reshape(D, D)
    assert validate.monodromy_residual(Uref, res.quasienergies, res.modes, T) < 1e-5


def test_omega_batching_matches_per_point_scipy(kerr64):
    E, V = kerr64
    omegas = np.array([0.8, 1.0, 1.3])
    sys_ = floss.System(E=E, drives=[floss.CosDrive(V, amp=0.25, omega=omegas)])
    res = floss.floquet(sys_, rtol=1e-10, precision="c128")
    assert res.quasienergies.shape == (3, len(E))
    for i, w in enumerate(omegas):
        T = 2 * np.pi / w
        Uref = scipy_reference(E, [V], [0.25], [w], [0.0], T)
        assert validate.monodromy_residual(Uref, res.quasienergies[i], res.modes[i], T) < 1e-5


def test_amp_omega_outer_product_batch(kerr64):
    E, V = kerr64
    amps = np.array([0.1, 0.3])[:, None]
    omegas = np.array([0.9, 1.0, 1.2])[None, :]
    sys_ = floss.System(E=E, drives=[floss.CosDrive(V, amp=amps, omega=omegas)])
    res = floss.floquet(sys_, rtol=1e-8)
    assert res.quasienergies.shape == (2, 3, len(E))
    assert res.modes.shape == (2, 3, len(E), len(E))


def test_incommensurate_drives_rejected(kerr64):
    E, V = kerr64
    with pytest.raises(ValueError, match="incommensurate"):
        floss.System(
            E=E,
            drives=[floss.CosDrive(V, omega=1.0), floss.CosDrive(V, omega=np.sqrt(2))],
        ).resolve_batch()


def test_certify_reports_small_certificate(kerr64):
    E, V = kerr64
    sys_ = floss.System(E=E, drives=[floss.CosDrive(V, amp=0.3, omega=1.0)])
    res = floss.floquet(sys_, rtol=1e-10, precision="c128", certify=True)
    assert res.info.certificate is not None and res.info.certificate < 1e-6


def test_micromotion_matches_scipy_propagator(kerr64):
    E, V = kerr64
    T = 2 * np.pi
    ts = np.array([0.3 * T, 0.7 * T])
    sys_ = floss.System(E=E, drives=[floss.CosDrive(V, amp=0.3, omega=1.0)])
    res = floss.floquet(sys_, rtol=1e-10, precision="c128", store_micromotion=True)
    phi_t = res.modes_at(ts)  # (2, D, D)
    Ut = scipy_reference(E, [V], [0.3], [1.0], [0.0], T, ts=ts)
    for i in range(len(ts)):
        expect = (Ut[i] @ res.modes) * np.exp(1j * res.quasienergies * ts[i])[None, :]
        assert np.max(np.abs(phi_t[i] - expect)) < 1e-6
