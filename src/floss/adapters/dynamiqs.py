"""dynamiqs-shaped adapter: ``floquet(H0, drives, T) -> result`` with
``.quasienergies`` / ``.modes`` in dynamiqs conventions.

The primary form takes explicit arrays. If dynamiqs is installed, a
best-effort constructor from ``dq.constant(H0) + dq.modulated(f, V)`` trees is
exposed, but the explicit form is the supported contract.
"""

from __future__ import annotations

import numpy as np

from ..core import floquet as _floquet
from ..system import CosDrive, System

__all__ = ["floquet"]


def floquet(H0, drives, T=None, *, rtol: float = 1e-8, **opts):
    """Explicit-args form.

    ``H0``: (D, D) Hermitian (dense or diagonal); ``drives``: list of
    ``(V, amp, omega)`` or ``(V, amp, omega, phase)`` tuples (amp/omega may be
    arrays — batching); ``T``: optional consistency check against 2*pi/omega_0.
    """
    H0 = np.asarray(H0)
    ds = []
    for d in drives:
        V, amp, omega, *rest = d
        ds.append(CosDrive(np.asarray(V), amp=amp, omega=omega, phase=rest[0] if rest else 0.0))
    if np.allclose(H0, np.diag(np.diagonal(H0))):
        sys_ = System(E=np.real(np.diagonal(H0)), drives=ds)
    else:
        sys_ = System(H0=H0, drives=ds)
    if T is not None:
        w0 = np.min(np.asarray(ds[0].omega))
        if not np.allclose(2 * np.pi / w0, T, rtol=1e-9):
            raise ValueError("T does not match 2*pi/omega of the first drive")
    return _floquet(sys_, rtol=rtol, **opts)
