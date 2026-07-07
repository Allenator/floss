import numpy as np
import pytest
from scipy.integrate import solve_ivp


def scipy_reference(E, Vs, amps, omegas, phases, T, rtol=1e-12, ts=None):
    """Ground-truth propagator(s) via DOP853 on the full matrix ODE."""
    D = len(E)
    H0 = np.diag(E).astype(np.complex128)

    def rhs(t, y):
        H = H0.copy()
        for V, a, w, p in zip(Vs, amps, omegas, phases):
            H = H + a * np.cos(w * t + p) * V
        return (-1j * (H @ y.reshape(D, D))).ravel()

    t_eval = None if ts is None else np.asarray(ts)
    sol = solve_ivp(
        rhs, (0.0, T), np.eye(D, dtype=np.complex128).ravel(),
        method="DOP853", rtol=rtol, atol=rtol, t_eval=t_eval, dense_output=False,
    )
    assert sol.success
    if ts is None:
        return sol.y[:, -1].reshape(D, D)
    return sol.y.T.reshape(-1, D, D)


@pytest.fixture
def kerr64():
    """Small driven-Kerr instance: diagonal H0, tridiagonal drive."""
    D = 16
    k = np.arange(D)
    E = 1.0 * k - 0.01 * k * (k - 1)
    a = np.diag(np.sqrt(np.arange(1, D)), 1)
    V = a + a.T
    return E, V
