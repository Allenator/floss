// XLA FFI custom call: batched complex128 matmul routed through cuBLAS with
// CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT (Ozaki-1 fixed-point FP64 emulation,
// cuBLAS >= 13.0u2). Host-API only — build with g++, no nvcc required.
// Row-major (numpy) C = A @ B is computed as column-major C^T = B^T A^T.
#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

static cublasHandle_t g_handle = nullptr;

static ffi::Error EmulZgemmImpl(cudaStream_t stream, ffi::Buffer<ffi::C128> a,
                                ffi::Buffer<ffi::C128> b,
                                ffi::ResultBuffer<ffi::C128> c) {
  auto ad = a.dimensions();
  auto bd = b.dimensions();
  if (ad.size() < 2 || bd.size() != ad.size())
    return ffi::Error::InvalidArgument("emul_zgemm: rank mismatch");
  const int64_t rank = ad.size();
  const int64_t M = ad[rank - 2], K = ad[rank - 1];
  const int64_t Kb = bd[rank - 2], N = bd[rank - 1];
  if (K != Kb) return ffi::Error::InvalidArgument("emul_zgemm: inner dim mismatch");
  int64_t batch = 1;
  for (int64_t i = 0; i < rank - 2; ++i) {
    if (ad[i] != bd[i])
      return ffi::Error::InvalidArgument("emul_zgemm: batch dim mismatch");
    batch *= ad[i];
  }
  if (g_handle == nullptr) {
    if (cublasCreate(&g_handle) != CUBLAS_STATUS_SUCCESS)
      return ffi::Error::Internal("emul_zgemm: cublasCreate failed");
    // Programmatic equivalent of CUBLAS_EMULATE_DOUBLE_PRECISION=1 +
    // CUBLAS_EMULATION_STRATEGY=eager: opt this handle's f64 routines into
    // fixed-point (Ozaki) emulation. Mantissa control stays DYNAMIC (ADP).
    cublasSetMathMode(g_handle, (cublasMath_t)(CUBLAS_DEFAULT_MATH |
                                               CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
    cublasSetEmulationStrategy(g_handle, CUBLAS_EMULATION_STRATEGY_EAGER);
    // NOTE: do NOT cublasSetWorkspace here — a user-provided workspace with
    // FP64 fixed-point emulation produced silently wrong results (rel-diff
    // ~0.15 vs 1e-16 without; cuBLAS 13.6.0). Let cuBLAS manage its own.
    // EMUL_MANTISSA_BITS=<n>: switch from DYNAMIC (ADP operand analysis per
    // call) to FIXED mantissa depth — the tolerance-matching knob, and a
    // diagnostic for whether ADP analysis is the in-step overhead.
    if (const char* mb = std::getenv("EMUL_MANTISSA_BITS")) {
      cublasSetFixedPointEmulationMantissaControl(
          g_handle, CUDA_EMULATION_MANTISSA_CONTROL_FIXED);
      cublasSetFixedPointEmulationMaxMantissaBitCount(g_handle, atoi(mb));
    }
  }
  cublasSetStream(g_handle, stream);
  const cuDoubleComplex one = {1.0, 0.0}, zero = {0.0, 0.0};
  const cuDoubleComplex* pa = reinterpret_cast<const cuDoubleComplex*>(a.typed_data());
  const cuDoubleComplex* pb = reinterpret_cast<const cuDoubleComplex*>(b.typed_data());
  cuDoubleComplex* pc = reinterpret_cast<cuDoubleComplex*>(c->typed_data());
  cublasStatus_t st;
  if (batch == 1) {
    // plain Zgemm takes a faster emulated path than strided-batched
    // (measured: 70 vs 87 ms at D=8192, and engages at smaller D)
    st = cublasZgemm(g_handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, pb, N,
                     pa, K, &zero, pc, N);
  } else {
    st = cublasZgemmStridedBatched(g_handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                                   &one, pb, N, K * N, pa, K, M * K, &zero, pc,
                                   N, M * N, batch);
  }
  if (st != CUBLAS_STATUS_SUCCESS) {
    static char msg[128];
    snprintf(msg, sizeof(msg),
             "emul_zgemm: cublasZgemmStridedBatched failed, status=%d (M=%ld N=%ld K=%ld b=%ld)",
             (int)st, (long)M, (long)N, (long)K, (long)batch);
    return ffi::Error::Internal(msg);
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(EmulZgemm, EmulZgemmImpl,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::C128>>()
                                  .Arg<ffi::Buffer<ffi::C128>>()
                                  .Ret<ffi::Buffer<ffi::C128>>());
