"""Problem specification: static Hamiltonian + structured periodic drives.

The solver's contract is ``H(t) = H0 + sum_j amp_j * cos(omega_j t + phase_j) * V_j``
with all drive frequencies integer multiples of a common base (one period T).
Structured drives — rather than opaque callables — are what enable the
interaction-picture phase masks, Sambe eligibility, method auto-selection, and
first-class batching over amplitudes and frequencies.

Batch semantics follow numpy broadcasting: the leading axes of ``E`` (or
``H0``) and of every drive parameter (``amp``, ``omega``, ``phase``) are
broadcast together into one batch. Build outer-product sweeps the numpy way,
e.g. ``amp=a[:, None], omega=w[None, :]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["CosDrive", "System"]


@dataclass
class CosDrive:
    """One cosine drive term ``amp * cos(omega t + phase) * V``.

    ``V`` is a (D, D) Hermitian operator; ``amp``/``omega``/``phase`` are
    scalars or arrays (broadcast into the batch).
    """

    V: np.ndarray
    amp: np.ndarray | float = 1.0
    omega: np.ndarray | float = 1.0
    phase: np.ndarray | float = 0.0

    def __post_init__(self):
        self.V = np.asarray(self.V)
        if self.V.ndim != 2 or self.V.shape[0] != self.V.shape[1]:
            raise ValueError("CosDrive.V must be a square (D, D) matrix")
        if np.max(np.abs(self.V - self.V.conj().T)) > 1e-12 * max(1.0, float(np.max(np.abs(self.V)))):
            raise ValueError("CosDrive.V must be Hermitian")


@dataclass
class System:
    """Static Hamiltonian plus periodic drives.

    Provide either ``E`` — diagonal energies, shape (..., D) — or a dense
    Hermitian ``H0`` (D, D), which is diagonalized once (the returned modes are
    rotated back to the original basis).
    """

    E: np.ndarray | None = None
    H0: np.ndarray | None = None
    drives: list[CosDrive] = field(default_factory=list)

    # populated in __post_init__
    frame: np.ndarray | None = None  # H0 eigenbasis when dense H0 given

    def __post_init__(self):
        if (self.E is None) == (self.H0 is None):
            raise ValueError("provide exactly one of E (diagonal energies) or H0 (dense)")
        if self.H0 is not None:
            H0 = np.asarray(self.H0)
            if H0.ndim != 2:
                raise ValueError("dense H0 must be a single (D, D) matrix")
            if np.max(np.abs(H0 - H0.conj().T)) > 1e-12 * max(1.0, float(np.max(np.abs(H0)))):
                raise ValueError("H0 must be Hermitian")
            evals, evecs = np.linalg.eigh(H0)
            self.E = evals
            self.frame = evecs
        self.E = np.asarray(self.E, dtype=np.float64)
        self.drives = list(self.drives)
        if not self.drives:
            raise ValueError("at least one drive is required (undriven systems have no Floquet problem)")
        D = self.E.shape[-1]
        for d in self.drives:
            if d.V.shape != (D, D):
                raise ValueError(f"drive V shape {d.V.shape} != (D, D)=({D}, {D})")

    @property
    def dim(self) -> int:
        return self.E.shape[-1]

    def drive_V(self, j: int) -> np.ndarray:
        """Drive operator j, rotated into the diagonal frame if one is active."""
        V = self.drives[j].V
        if self.frame is not None:
            V = self.frame.conj().T @ V @ self.frame
        return V

    def resolve_batch(self):
        """Broadcast all batch axes; returns (batch_shape, E, amps, ratios, phases, omega_base, T).

        ``ratios`` are the integer multiples omega_j / omega_base (validated
        commensurate); all returned arrays are broadcast to ``batch_shape``
        (E gains a trailing D axis).
        """
        E = self.E
        param_shapes = [np.shape(p) for d in self.drives for p in (d.amp, d.omega, d.phase)]
        batch_shape = np.broadcast_shapes(E.shape[:-1], *param_shapes)
        D = self.dim

        Eb = np.broadcast_to(E, batch_shape + (D,))
        amps, omegas, phases = [], [], []
        for d in self.drives:
            amps.append(np.broadcast_to(np.asarray(d.amp, dtype=np.float64), batch_shape))
            omegas.append(np.broadcast_to(np.asarray(d.omega, dtype=np.float64), batch_shape))
            phases.append(np.broadcast_to(np.asarray(d.phase, dtype=np.float64), batch_shape))

        omega_base = omegas[0]
        if np.any(omega_base <= 0):
            raise ValueError("drive omega must be positive")
        ratios = []
        for k, w in enumerate(omegas):
            r = w / omega_base
            r_int = np.round(r)
            if np.max(np.abs(r - r_int)) > 1e-9 or np.any(r_int < 1):
                raise ValueError(
                    f"drive {k} is incommensurate with drive 0 (omega ratio {np.max(r):g}); "
                    "monodromy-based Floquet methods require a common period — "
                    "see the extended two-frequency formulation instead"
                )
            ratios.append(r_int.astype(np.int64))
        T = 2 * np.pi / omega_base
        return batch_shape, Eb, np.stack(amps), np.stack(ratios), np.stack(phases), omega_base, T
