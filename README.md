# floss

Fast Floquet solvers for periodically driven quantum systems, on JAX.

Given `H(t) = H0 + Σ_j amp_j · cos(ω_j t + φ_j) · V_j` (commensurate drives),
floss computes Floquet quasienergies and modes — the eigen-system of the
one-period propagator — batched over drive amplitudes, drive frequencies, and
static-Hamiltonian parameters, on CPU or GPU.

Two ideas make it fast, both exact reformulations rather than approximations:

- **Interaction-picture propagation**: the analytically-known phases of `H0`
  are factored out of the ODE, so the integrator resolves only drive-induced
  dynamics. Step counts drop by orders of magnitude for stiff spectra, and
  single precision becomes viable.
- **Structured monodromy eigensolve**: the one-period propagator is unitary,
  so a Cayley transform turns its eigenproblem Hermitian — batched `eigh`
  (with autodiff support) replaces the general `eig`, which is unbatchable and
  non-differentiable on GPU.

A folded extended-space (Sambe) backend covers the weak-drive and
micromotion-dense regimes, selected automatically or by hand.

Benchmarks are forthcoming; the design targets large batched parameter sweeps
(spectroscopy maps, branch analysis) where shipped Floquet pipelines are
serial in the sweep.

## Install

```bash
pip install -e .            # CPU
pip install -e '.[cuda]'    # NVIDIA GPU (CUDA 13 wheels)
pip install -e '.[test]' && pytest
```

## Quickstart

```python
import numpy as np
import floss

D = 64
a = np.diag(np.sqrt(np.arange(1, D)), 1)             # lowering operator
E = 1.0 * np.arange(D) - 0.01 * np.arange(D) * (np.arange(D) - 1)

sys = floss.System(
    E=E,                                              # diagonal H0 (or H0=dense)
    drives=[floss.CosDrive(a + a.T,                   # V (Hermitian)
                           amp=np.linspace(0.1, 0.5, 40)[:, None],   # batch axis 0
                           omega=np.linspace(0.9, 1.1, 25)[None, :]  # batch axis 1
                           )],
)

res = floss.floquet(sys, rtol=1e-8, certify=True)
res.quasienergies    # (40, 25, D), folded to (-omega/2, omega/2]
res.modes            # (40, 25, D, D), mode k in column [..., :, k]
res.info             # method, precision, step counts, residual certificate

floss.track_branches(res, axis=0)                     # keep branch identity along the amp sweep
floss.gauge_fix(res)                                  # real-positive bare-overlap phase convention
```

Conventions: `U(T) Φ_k = exp(-i ε_k T) Φ_k`; quasienergies are Brillouin-zone
folded; modes are columns at `t = 0` in the basis you specified; `modes_at(t)`
gives micromotion (solve with `store_micromotion=True`).

Adapters with familiar call shapes live in `floss.adapters.dynamiqs` and
`floss.adapters.qutip` (explicit-array forms; see docstrings).

## Scope

Closed systems, strictly periodic (commensurate) drives, full spectrum.
Out of scope by design — and rejected loudly rather than approximated:
dissipative one-period maps (the Cayley step requires unitarity),
incommensurate multi-tone drives (no common period exists).

## License

MIT.
