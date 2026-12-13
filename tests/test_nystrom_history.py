# SPDX-License-Identifier: MIT
"""Heteroscedastic observation weights in low-rank energy fits."""

import numpy as np
import pytest

pytestmark = pytest.mark.surfaces


def test_last_band_includes_product_with_prepended_singletons():
    from rgpycrumbs.surfaces import NystromGradientIMQ

    x = np.arange(7, dtype=float)[:, None]
    fit = NystromGradientIMQ(
        x, x[:, 0], n_inducing=3, nimags=3, optimize=False, length_scale=0.8
    )
    np.testing.assert_array_equal(fit.x_inducing, x[-3:])


def test_weighted_nystrom_matches_dense_projected_covariance():
    from rgpycrumbs.surfaces import NystromGradientIMQ
    from rgpycrumbs.surfaces._kernels import (
        gradient_kernel_matrix,
        k_matrix_imq_grad_map,
    )

    x = np.array([[-0.3], [0.2], [0.85], [1.4]])
    y = np.array([0.0, 0.7, 0.41, 0.22])
    gradients = np.array([[0.1], [0.11], [-0.13], [0.0]])
    noise = np.array([3.0, 1.1, 0.012, 0.026])
    length, jitter = 0.85, 0.02
    model = NystromGradientIMQ(
        x,
        y,
        gradients,
        noise_per_obs=noise,
        n_inducing=2,
        nimags=2,
        smoothing=jitter,
        length_scale=length,
        optimize=False,
    )
    # Direct Gaussian conditioning with Q = Knm Kmm^-1 Kmn.
    k = np.asarray(gradient_kernel_matrix(k_matrix_imq_grad_map, x, length))
    basis = k[:, -4:]
    q = basis @ np.linalg.solve(k[-4:, -4:] + jitter * np.eye(4), basis.T)
    diag = np.column_stack((noise, noise / length**2)).ravel()
    target = np.column_stack((y - y.mean(), gradients)).ravel()
    system = q + np.diag(diag)
    mean = q @ np.linalg.solve(system, target)
    variance = np.diag(k) - np.diag(q @ np.linalg.solve(system, q))
    np.testing.assert_allclose(model(x), mean[::2] + y.mean(), atol=2e-5)
    np.testing.assert_allclose(model.predict_var(x), variance[::2], atol=2e-5)


@pytest.mark.parametrize("noise", [[0.1], [0.1, -0.5], [np.nan, 0.1]])
def test_invalid_observation_variance(noise):
    from rgpycrumbs.surfaces import NystromGradientIMQ

    with pytest.raises(ValueError, match="noise_per_obs"):
        NystromGradientIMQ([[0.0], [1.0]], [0, 1], noise_per_obs=noise)
