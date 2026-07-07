import numpy as np
import pytest

import jax

gpu = pytest.mark.skipif(
    not any(d.platform == "gpu" for d in jax.devices()), reason="requires a CUDA device"
)


@gpu
def test_emul_matmul_matches_native_small():
    from floss import _emul

    if not _emul.available():
        pytest.skip("emul extension not built (run src/floss/_emul/build.sh)")
    import jax.numpy as jnp

    rng = np.random.default_rng(0)
    for shape in [(96, 96), (3, 64, 64)]:
        a = jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape), dtype=jnp.complex128)
        r = _emul.matmul(a, a)
        rel = float(jnp.linalg.norm(r - a @ a) / jnp.linalg.norm(a @ a))
        assert rel < 1e-13
