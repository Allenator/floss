"""Precision policy: dtype and (optional) emulated-GEMM tier selection.

Precision is a policy, not a dtype. ``'auto'`` picks the working dtype from
the requested tolerance; the tolerance-matched emulated-FP64 tier (Ozaki
fixed-point on integer tensor cores, cuBLAS >= 13.0u2) is *opt-in* via
``precision=('emulated', bits)`` and is gated hard: dense couplings, per-matrix
D >= 4096, and FIXED mantissa mode only at D >= 16384 (a documented
silent-corruption regime exists below that; every enabled configuration must
pass the fingerprint gate in :mod:`floss.validate` before results are used).
The mantissa sizing rule is ``bits ~ log2(S / eps) + guard``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax.numpy as jnp

__all__ = ["PrecisionPlan", "resolve_precision", "mantissa_bits_for"]

_C64_RTOL_FLOOR = 1e-7  # ~c64 eps; tolerances at/above this are empirically achievable


@dataclass(frozen=True)
class PrecisionPlan:
    cdtype: object  # jnp.complex64 | jnp.complex128
    emulated_bits: int | None = None  # None => native

    @property
    def label(self) -> str:
        base = "complex64" if self.cdtype == jnp.complex64 else "complex128"
        return base if self.emulated_bits is None else f"{base}+emulated[{self.emulated_bits}b]"


def mantissa_bits_for(eps: float, steps: int, guard: int = 8) -> int:
    """Mantissa depth so per-solve emulated-GEMM noise stays below ``eps``."""
    return min(55, max(20, math.ceil(math.log2(max(steps, 1) / eps)) + guard))


def resolve_precision(precision, rtol: float, dim: int) -> PrecisionPlan:
    if precision == "auto":
        return PrecisionPlan(jnp.complex64 if rtol >= _C64_RTOL_FLOOR else jnp.complex128)
    if precision == "c64":
        if rtol < _C64_RTOL_FLOOR:
            raise ValueError(f"rtol={rtol:g} is below the complex64 floor (~{_C64_RTOL_FLOOR:g})")
        return PrecisionPlan(jnp.complex64)
    if precision == "c128":
        return PrecisionPlan(jnp.complex128)
    if isinstance(precision, tuple) and len(precision) == 2 and precision[0] == "emulated":
        bits = int(precision[1])
        if dim < 4096:
            raise ValueError(
                "emulated-FP64 GEMMs are slower than native below per-matrix D ~ 4096 "
                f"(got D={dim}); use precision='c128'"
            )
        if dim < 16384:
            raise ValueError(
                "FIXED-mantissa FP64 emulation has a documented silent-corruption regime "
                f"below per-matrix D = 16384 in compiled pipelines (got D={dim}); "
                "use precision='c128' at this size"
            )
        if not (20 <= bits <= 55):
            raise ValueError("emulated mantissa bits must be in [20, 55]")
        return PrecisionPlan(jnp.complex128, emulated_bits=bits)
    raise ValueError(f"unknown precision spec: {precision!r}")
