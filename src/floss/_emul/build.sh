#!/usr/bin/env bash
# Build the emulated-ZGEMM FFI extension against the jax-bundled XLA FFI headers
# and the pip-wheel cuBLAS/cudart (>= 13.0u2 required). Host-only code: g++.
# Wheels ship only versioned sonames (libcublas.so.13) — linking -l:... avoids a
# silent fallback to an older system CUDA that lacks the emulation symbols.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python3}"

XLA_INC=$("$PY" -c "import jax; print(jax.ffi.include_dir())")
NVROOT=$("$PY" -c "import nvidia, os; print(os.path.join(list(nvidia.__path__)[0], 'cu13'))")
echo "XLA_INC=$XLA_INC"
echo "NVROOT=$NVROOT"

g++ -O2 -std=c++17 -shared -fPIC emul_zgemm.cc -o libemulzgemm.so \
  -I"$XLA_INC" -I"$NVROOT/include" \
  -L"$NVROOT/lib" -l:libcublas.so.13 -l:libcudart.so.13 \
  -Wl,-rpath,"$NVROOT/lib" -Wl,--no-undefined
echo BUILD_OK
