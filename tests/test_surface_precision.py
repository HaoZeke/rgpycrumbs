"""Equivalent length hints from a command line and a numeric table agree."""

import numpy as np
import pytest


@pytest.mark.surfaces
@pytest.mark.parametrize("precision", [np.float32, np.float64])
def test_length_scalar_does_not_change_precision(precision):
    import jax.numpy as jnp

    from rgpycrumbs.surfaces import FastIMQ, FastMatern, FastTPS, GradientIMQ

    x = np.array([[0, 0], [0.05, 0.02], [0.08, 0], [0.16, 0.01]], dtype=precision)
    y = 2 * x[:, 0] - x[:, 1]
    eps = np.float64(0.07196)
    expected = jnp.asarray(x).dtype
    for factory in (FastIMQ, FastMatern, FastTPS, GradientIMQ):
        models = [
            factory(x, y, smoothing=1e-4, length_scale=scale, optimize=False)
            for scale in (eps, float(eps))
        ]
        for model in models:
            sites = model.x if factory is GradientIMQ else model.x_obs
            assert sites.dtype == expected
            assert model(x).dtype == expected
        np.testing.assert_array_equal(models[0](x), models[1](x))
