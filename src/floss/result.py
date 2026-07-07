"""Result container: batched arrays plus a solve-info record."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["SolveInfo", "FloquetResult"]


@dataclass
class SolveInfo:
    method: str
    precision: str
    rtol: float
    steps: np.ndarray | None = None        # per-point adaptive step counts (ipode)
    sambe_M: int | None = None
    residual: float | None = None          # monodromy residual vs own U (when U kept)
    certificate: float | None = None       # residual vs an independent tightened solve
    warnings: list[str] = field(default_factory=list)


@dataclass
class FloquetResult:
    """Quasienergies and Floquet modes with named batch shape.

    ``quasienergies``: (*batch, D), folded to the first Brillouin zone, with the
    convention ``U(T) Phi_k = exp(-i qe_k T) Phi_k``.
    ``modes``: (*batch, D, D), mode k in column ``[..., :, k]``, at t = 0, in
    the basis the system was specified in.
    """

    quasienergies: np.ndarray
    modes: np.ndarray
    T: np.ndarray
    info: SolveInfo
    U: np.ndarray | None = None
    _micromotion: object = None  # backend-specific closure / data

    @property
    def batch_shape(self):
        return self.quasienergies.shape[:-1]

    @property
    def dim(self) -> int:
        return self.quasienergies.shape[-1]

    def modes_at(self, t):
        """Floquet modes at time(s) t: ``Phi_k(t) = exp(i qe_k t) U(t) Phi_k(0)``.

        For the Sambe backend this reads off the stored Fourier stack (free);
        for the ODE backend it triggers one extra period-solve at the stored
        tolerance (cost comparable to the original solve, then cached).
        """
        if self._micromotion is None:
            raise ValueError("micromotion unavailable: solve with store_micromotion=True")
        return self._micromotion(np.atleast_1d(np.asarray(t, dtype=np.float64)))
