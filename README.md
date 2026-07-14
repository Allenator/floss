# Floquet, except it's Super Speedy

`floss` — fast Floquet solvers for periodically driven quantum systems, on JAX.

Given `H(t) = H0 + Σ_j amp_j · cos(ω_j t + φ_j) · V_j` (commensurate drives), floss computes Floquet quasienergies and modes — the eigen-system of the one-period propagator — batched over drive amplitudes, drive frequencies, and static-Hamiltonian parameters, on CPU or GPU.

Two ideas make it fast, both exact reformulations rather than approximations:

- **Interaction-picture propagation**: the analytically-known phases of `H0` are factored out of the ODE, so the integrator resolves only drive-induced dynamics. Step counts drop by orders of magnitude for stiff spectra, and single precision becomes viable.
- **Structured monodromy eigensolve**: the one-period propagator is unitary, so a Cayley transform turns its eigenproblem Hermitian — batched `eigh` (with autodiff support) replaces the general `eig`, which is unbatchable and non-differentiable on GPU.

A folded extended-space (Sambe) backend covers the weak-drive and micromotion-dense regimes, selected automatically or by hand.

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

Conventions: `U(T) Φ_k = exp(-i ε_k T) Φ_k`; quasienergies are Brillouin-zone folded; modes are columns at `t = 0` in the basis you specified; `modes_at(t)` gives micromotion (solve with `store_micromotion=True`).

Adapters with familiar call shapes live in `floss.adapters.dynamiqs` and `floss.adapters.qutip` (explicit-array forms; see docstrings).

## Methodology

Every configuration is validated before it is timed. The machinery is framework-neutral and ships in `floss.validate`:

- **Ground truth**: scipy `DOP853` at `rtol = atol = 1e-12` on the full matrix ODE in complex128, practical to D ≈ 64; above that, cross-agreement of independent solver stacks at tight tolerance substitutes.
- **Metric 1 — quasienergies**: max circular distance between Brillouin-zone-folded, sorted quasienergies (handles the mod-ω ambiguity).
- **Metric 2 — eigenpairs**: the monodromy residual `max_k ‖U_ref Φ_k − exp(−i ε_k T) Φ_k‖`. It needs no eigenpair matching and catches a wrong propagator, wrong modes, and wrong sign or orientation conventions simultaneously; a residual of `r` is a backward-error certificate.
- **Convention self-calibration**: eigenvector orientation (columns vs rows) and quasienergy sign are resolved by minimizing the monodromy residual over the four combinations (`validate.calibrate`) — packages genuinely differ here.
- **Gates**: complex128 must reach quasienergy distance < 1e−6 and residual < 1e−5 against the reference; complex64 gets 5e−5 / 5e−4 (the single-precision floor).

`floss.floquet(..., certify=True)` runs this in-line: reference points are re-solved at tightened tolerance and the worst residual of the returned eigen-system is reported as `res.info.certificate`. Certified accuracy on the benchmark workload below: complex128 residuals 5.6e−10 (D=64) and 3.1e−8 (D=256) — at the reference noise floor — and complex64 at 3.6e−6 / 3.4e−5, inside its gates, confirming that the interaction picture re-enables single precision.

Timing protocol: an otherwise-idle machine, serialized exclusive runs, and the sweep batch streamed so the hot working set stays GPU-resident.

## Performance

Canonical workload: a driven Kerr oscillator, `H0 = (1+δ)·a†a − 0.01·a†a†aa` with drive `0.3·cos(t)·(a + a†)`, detuning δ swept across the batch; Hilbert dimension D, batch size B. Measured on an NVIDIA B200 (CUDA 13, JAX ≥ 0.10 wheels), milliseconds per sweep point:

| ms/pt | D=64 B=1 | D=64 B=64 | D=256 B=1 | D=256 B=64 |
|---|---:|---:|---:|---:|
| floss, IP-ODE + Cayley (complex128) | 13.6 | 0.28 | 28.6 | 4.4 |
| floss, IP-ODE + Cayley (complex64) | 13.3 | 0.29 | 29.0 | 4.5 |
| best off-the-shelf GPU pipeline | 55.1 | 7.6 | 1305 | 151.8 |

The baseline is the fastest shipped configuration measured: a lab-frame adaptive-ODE monodromy with GPU general (non-Hermitian) eig — dynamiqs under jax ≥ 0.10, whose `cusolver` geev is already well ahead of the host eig path older stacks use. Against it, floss is **34× at D=256/B=64 and 46× at B=1, in full double precision**; complex64 and complex128 time within 1% because the accelerated pipeline is latency-bound at these sizes, so double precision is free.

Where the speedup comes from, measured separately:

- **Stiffness removed**: adaptive step counts are 42/70 at D=64/256 (rtol 1e−6) in the interaction picture versus 103/4481 in the lab frame — the integrator no longer resolves the static spectrum's analytically-known phases.
- **Eigensolve batched**: the Cayley transform makes the monodromy eigenproblem Hermitian, so batched `eigh` runs at ~0.24 ms/instance (B=64, D=256) where the general `eig` runs serially at ~56 ms/instance — no batched geev exists in any vendor library.

The built-in residual gate costs about 0.8 ms/pt at D=256/B=64 (5.2 with, 4.4 without). The folded-Sambe backend certifies on the same workload and is competitive only at weak drive (159 ms/pt at D=64 with M=16, flat in batch) — the tradeoff `method='auto'` encodes. An optional emulated-FP64 GEMM tier (integer-tensor-core Ozaki emulation, cuBLAS ≥ 13.0u2) adds 1.8–3.7× on the GEMM stream of large dense problems at per-matrix D ≥ 16384 with tolerance-matched mantissa depth; it is hard-gated and requires `certify=True` because current cuBLAS emulation has documented silent-corruption regimes.

## Scope

Closed systems, strictly periodic (commensurate) drives, full spectrum. Out of scope: dissipative one-period maps (the Cayley step requires unitarity) and incommensurate multi-tone drives (no common period exists). Both raise errors rather than being approximated.

## License

MIT.
