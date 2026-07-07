import numpy as np
import pytest

import floss
from floss import validate

from conftest import scipy_reference


def test_sambe_weak_drive_matches_scipy(kerr64):
    E, V = kerr64
    T = 2 * np.pi
    sys_ = floss.System(E=E, drives=[floss.CosDrive(V, amp=0.05, omega=1.0)])
    res = floss.floquet(sys_, rtol=1e-9, precision="c128", method="sambe", store_micromotion=True)
    Uref = scipy_reference(E, [V], [0.05], [1.0], [0.0], T)
    assert validate.monodromy_residual(Uref, res.quasienergies, res.modes, T) < 1e-5
    assert res.info.sambe_M is not None


def test_sambe_micromotion_matches_scipy(kerr64):
    E, V = kerr64
    T = 2 * np.pi
    ts = np.array([0.25 * T])
    sys_ = floss.System(E=E, drives=[floss.CosDrive(V, amp=0.05, omega=1.0)])
    res = floss.floquet(sys_, rtol=1e-9, method="sambe", store_micromotion=True)
    phi_t = res.modes_at(ts)
    Ut = scipy_reference(E, [V], [0.05], [1.0], [0.0], T, ts=ts)
    expect = (Ut[0] @ res.modes) * np.exp(1j * res.quasienergies * ts[0])[None, :]
    assert np.max(np.abs(phi_t[0] - expect)) < 1e-5


def test_method_auto_picks_sambe_for_weak_ipode_for_strong(kerr64):
    E, V = kerr64
    weak = floss.floquet(
        floss.System(E=E, drives=[floss.CosDrive(V, amp=0.005, omega=1.0)]), rtol=1e-8
    )
    strong = floss.floquet(
        floss.System(E=E, drives=[floss.CosDrive(V, amp=0.5, omega=1.0)]), rtol=1e-8
    )
    assert weak.info.method == "sambe"
    assert strong.info.method == "ipode"


def test_track_branches_keeps_identity_through_crossing():
    # two-level avoided crossing swept via detuning of E
    D = 2
    V = np.array([[0.0, 1.0], [1.0, 0.0]])
    dets = np.linspace(-0.4, 0.4, 21)
    E = np.stack([np.zeros_like(dets), 1.0 + dets], axis=-1)  # (21, 2)
    sys_ = floss.System(E=E, drives=[floss.CosDrive(V, amp=0.15, omega=1.0)])
    res = floss.floquet(sys_, rtol=1e-9, precision="c128")
    floss.track_branches(res, axis=0)
    # after tracking, each branch's mode overlap between neighbors stays high
    for i in range(1, len(dets)):
        ov = np.abs(np.sum(res.modes[i - 1].conj() * res.modes[i], axis=0))
        assert np.min(ov) > 0.9


def test_gauge_fix_real_positive(kerr64):
    E, V = kerr64
    sys_ = floss.System(E=E, drives=[floss.CosDrive(V, amp=0.3, omega=1.0)])
    res = floss.floquet(sys_, rtol=1e-8)
    floss.gauge_fix(res)
    D = len(E)
    flat = res.modes.reshape(-1, D, D)
    for m in flat:
        idx = np.argmax(np.abs(m), axis=0)
        vals = m[idx, np.arange(D)]
        assert np.all(vals.real > 0)
        assert np.max(np.abs(vals.imag)) < 1e-8 * np.max(np.abs(vals.real))


def test_adapters_smoke(kerr64):
    E, V = kerr64
    from floss.adapters import dynamiqs as fdq
    from floss.adapters import qutip as fqt

    r = fdq.floquet(np.diag(E), [(V, 0.3, 1.0)], rtol=1e-8)
    assert r.quasienergies.shape == (len(E),)

    fb = fqt.FloquetBasis(np.diag(E), [(V, 0.3, 1.0)], rtol=1e-8)
    assert fb.e_quasi.shape == (len(E),)
    m0 = fb.mode(0.0)
    assert len(m0) == len(E) and m0[0].shape == (len(E), 1)


def test_precision_validation_errors(kerr64):
    E, V = kerr64
    sys_ = floss.System(E=E, drives=[floss.CosDrive(V, amp=0.3, omega=1.0)])
    with pytest.raises(ValueError, match="complex64 floor"):
        floss.floquet(sys_, rtol=1e-10, precision="c64")
    with pytest.raises(ValueError, match="D ~ 4096"):
        floss.floquet(sys_, rtol=1e-8, precision=("emulated", 39))
