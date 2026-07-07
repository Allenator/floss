"""QuTiP-shaped adapter: a ``FloquetBasis`` facsimile exposing ``.e_quasi`` and
``.mode(t)`` so codebases written against ``qutip.FloquetBasis`` can swap their
inner solve without touching downstream analysis.

Construct from explicit arrays (not QobjEvo): ``FloquetBasis(H0, drives)`` with
drives as ``(V, amp, omega[, phase])`` tuples. If qutip is installed, ``Qobj``
inputs are unwrapped via ``.full()``.
"""

from __future__ import annotations

import numpy as np

from ..core import floquet as _floquet
from ..system import CosDrive, System

__all__ = ["FloquetBasis"]


def _unwrap(x):
    return np.asarray(x.full()) if hasattr(x, "full") else np.asarray(x)


class FloquetBasis:
    def __init__(self, H0, drives, *, rtol: float = 1e-8, **opts):
        H0 = _unwrap(H0)
        ds = [
            CosDrive(_unwrap(d[0]), amp=d[1], omega=d[2], phase=d[3] if len(d) > 3 else 0.0)
            for d in drives
        ]
        if np.allclose(H0, np.diag(np.diagonal(H0))):
            sys_ = System(E=np.real(np.diagonal(H0)), drives=ds)
        else:
            sys_ = System(H0=H0, drives=ds)
        self._res = _floquet(sys_, rtol=rtol, store_micromotion=True, **opts)
        if self._res.batch_shape:
            raise ValueError("the FloquetBasis facsimile is per-point; use floss.floquet for batches")
        self.T = float(self._res.T)

    @property
    def e_quasi(self) -> np.ndarray:
        return self._res.quasienergies

    def mode(self, t: float, data: bool = False):
        """Floquet modes at time t, as a list of (D, 1) column vectors."""
        phi = self._res.modes_at(float(t))[0]  # (D, D)
        return [phi[:, k : k + 1] for k in range(phi.shape[1])]
