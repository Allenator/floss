"""Optional emulated-FP64 GEMM tier (Ozaki fixed-point on integer tensor cores).

Requires an NVIDIA Blackwell-class GPU, cuBLAS >= 13.0u2 (the pip
``nvidia-cublas-cu13`` wheel bundled with ``jax[cuda13]`` qualifies), and a
one-time build: ``bash src/floss/_emul/build.sh`` (g++ only, no nvcc).

Hard-won guard rails, enforced here and in :mod:`floss.precision`:

- never combine ``cublasSetWorkspace`` with FP64 emulation (silent corruption,
  cuBLAS 13.6.0) — the extension lets cuBLAS manage its own workspace;
- FIXED mantissa mode only at per-matrix D >= 16384 (a documented
  silent-corruption regime exists at smaller sizes in compiled pipelines);
- every enabled configuration must pass a fingerprint check against the native
  path before results are used (``floss.floquet(..., certify=True)`` is
  mandatory with this tier).
"""

from __future__ import annotations

import ctypes
import os

import jax

_registered = False


def available() -> bool:
    return os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libemulzgemm.so"))


def _ensure(mantissa_bits: int | None = None):
    global _registered
    if not _registered:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libemulzgemm.so")
        if not os.path.exists(path):
            raise RuntimeError(
                "emulated-GEMM extension not built; run: bash "
                + os.path.join(os.path.dirname(os.path.abspath(__file__)), "build.sh")
            )
        if mantissa_bits is not None:
            os.environ["EMUL_MANTISSA_BITS"] = str(int(mantissa_bits))
        lib = ctypes.CDLL(path)
        jax.ffi.register_ffi_target("floss_emul_zgemm", jax.ffi.pycapsule(lib.EmulZgemm), platform="CUDA")
        _registered = True


def matmul(a, b, mantissa_bits: int | None = None):
    """complex128 (..., M, K) @ (..., K, N) through cuBLAS FP64 emulation."""
    _ensure(mantissa_bits)
    out = jax.ShapeDtypeStruct((*a.shape[:-1], b.shape[-1]), a.dtype)
    return jax.ffi.ffi_call("floss_emul_zgemm", out, vmap_method="broadcast_all")(a, b)
