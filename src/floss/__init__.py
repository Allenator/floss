"""floss — fast Floquet solvers for periodically driven quantum systems.

Interaction-picture propagation plus a structured (Cayley/eigh) monodromy
eigensolver, batched over amplitudes, frequencies, and static-Hamiltonian
parameters on JAX; a folded extended-space (Sambe) backend for the weak-drive
and micromotion-dense regimes; host-side branch tracking and gauge fixing.

float64 is enabled on import (like the surrounding ecosystem): the phase
arithmetic that makes the interaction picture exact requires it even when the
working precision is complex64.
"""

import jax as _jax

_jax.config.update("jax_enable_x64", True)

from .core import floquet
from .postproc import gauge_fix, track_branches
from .result import FloquetResult, SolveInfo
from .system import CosDrive, System
from . import adapters, validate

__all__ = [
    "CosDrive",
    "FloquetResult",
    "SolveInfo",
    "System",
    "adapters",
    "floquet",
    "gauge_fix",
    "track_branches",
    "validate",
]

__version__ = "0.1.0"
