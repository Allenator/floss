"""Host-side post-processing: branch tracking and gauge fixing.

These run *after* the batched solve, on numpy arrays — assignment problems and
gauge conventions have no business inside the jitted pipeline (and the Hungarian
algorithm has no traceable implementation; running it post-hoc on the computed
modes is both simpler and exactly as accurate).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .result import FloquetResult

__all__ = ["track_branches", "gauge_fix"]


def track_branches(result: FloquetResult, axis: int = 0, assignment: str = "hungarian") -> FloquetResult:
    """Reorder modes/quasienergies along one batch axis so branch k stays branch k.

    Sequentially matches each point's modes to the previous point's via the
    overlap matrix — Hungarian (one-to-one, robust near avoided crossings) or
    greedy argmax. Mutates and returns ``result``.
    """
    qe, modes = result.quasienergies, result.modes
    bshape = result.batch_shape
    if not bshape:
        return result
    axis = axis % len(bshape)
    # move the tracked axis to front, flatten the rest
    order = (axis,) + tuple(i for i in range(len(bshape)) if i != axis)
    qe_t = np.transpose(qe, order + (len(bshape),))
    modes_t = np.transpose(modes, order + (len(bshape), len(bshape) + 1))
    L = qe_t.shape[0]
    rest = int(np.prod(qe_t.shape[1:-1], dtype=np.int64))
    D = result.dim
    qe_f = qe_t.reshape(L, rest, D)
    modes_f = modes_t.reshape(L, rest, D, D)

    for r in range(rest):
        for i in range(1, L):
            ov = np.abs(modes_f[i - 1, r].conj().T @ modes_f[i, r])  # (prev k, new l)
            if assignment == "hungarian":
                row, col = linear_sum_assignment(-ov)
                perm = np.empty(D, dtype=np.int64)
                perm[row] = col
            else:
                perm = np.argmax(ov, axis=1)
            modes_f[i, r] = modes_f[i, r][:, perm]
            qe_f[i, r] = qe_f[i, r][perm]

    inv = np.argsort(order)
    result.quasienergies = np.transpose(qe_f.reshape(qe_t.shape), tuple(inv) + (len(bshape),))
    result.modes = np.transpose(modes_f.reshape(modes_t.shape), tuple(inv) + (len(bshape), len(bshape) + 1))
    return result


def gauge_fix(result: FloquetResult, reference="bare") -> FloquetResult:
    """Fix each mode's U(1) phase so its overlap with a reference is real-positive.

    ``reference='bare'`` uses the computational basis state of largest overlap
    per mode (the convention downstream displaced-state fits rely on); or pass
    an explicit (D, D) reference-columns array. Mutates and returns ``result``.
    """
    modes = result.modes
    D = result.dim
    flat = modes.reshape(-1, D, D)
    for i in range(flat.shape[0]):
        if isinstance(reference, str) and reference == "bare":
            ref_idx = np.argmax(np.abs(flat[i]), axis=0)  # dominant bare component per mode
            ov = flat[i][ref_idx, np.arange(D)]
        else:
            ov = np.einsum("lk,lk->k", np.asarray(reference).conj(), flat[i])
        ph = ov / np.where(np.abs(ov) == 0, 1.0, np.abs(ov))
        flat[i] = flat[i] * ph.conj()[None, :]
    result.modes = flat.reshape(modes.shape)
    return result
