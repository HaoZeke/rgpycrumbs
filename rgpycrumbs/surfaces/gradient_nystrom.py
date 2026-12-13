import jax
import jax.numpy as jnp
import jax.scipy.linalg as jlinalg
import numpy as np
from jax import jit, vmap

from rgpycrumbs.surfaces._base import BaseGradientSurface
from rgpycrumbs.surfaces._hyperparameters import (
    NYSTROM_RANDOM_SEED,
    covariance_roundoff_jitter,
    median_pairwise_distance,
    minimize_log_parameters,
    observation_noise,
    starting_noise,
)
from rgpycrumbs.surfaces._kernels import (
    gradient_kernel_matrix,
    imq_kernel_elem,
    k_matrix_imq_grad_map,
)
from rgpycrumbs.surfaces.gradient_imq import negative_mll_imq_map

# ==============================================================================
# NYSTROM GRADIENT-ENHANCED IMQ HELPERS
# ==============================================================================


@jit
def _stable_nystrom_grad_imq_solve(x, y_full, x_inducing, noise_scalar, epsilon):
    N = x.shape[0]
    M = x_inducing.shape[0]
    D_plus_1 = x.shape[1] + 1
    K_mm_blocks = k_matrix_imq_grad_map(x_inducing, x_inducing, epsilon)
    K_mm = K_mm_blocks.transpose(0, 2, 1, 3).reshape(M * D_plus_1, M * D_plus_1)
    jitter = (noise_scalar + covariance_roundoff_jitter(K_mm)) * jnp.eye(
        M * D_plus_1, dtype=K_mm.dtype
    )
    K_mm = K_mm + jitter
    L = jnp.linalg.cholesky(K_mm)
    K_nm_blocks = k_matrix_imq_grad_map(x, x_inducing, epsilon)
    K_nm = K_nm_blocks.transpose(0, 2, 1, 3).reshape(N * D_plus_1, M * D_plus_1)
    K_mn = K_nm.T
    V = jlinalg.solve_triangular(L, K_mn, lower=True)
    S_base = V @ V.T
    sigma2 = noise_scalar + covariance_roundoff_jitter(S_base)
    S = S_base + sigma2 * jnp.eye(M * D_plus_1, dtype=K_mm.dtype)
    L_S = jnp.linalg.cholesky(S)
    Vy = V @ y_full.flatten()
    beta = jlinalg.cho_solve((L_S, True), Vy)
    alpha_m = jlinalg.solve_triangular(L.T, beta, lower=False)
    I_M = jnp.eye(M * D_plus_1, dtype=K_mm.dtype)
    S_inv = jlinalg.cho_solve((L_S, True), I_M)
    inner = I_M - sigma2 * S_inv
    L_inv = jlinalg.solve_triangular(L, I_M, lower=True)
    W = L_inv.T @ inner @ L_inv
    return alpha_m, W


@jit
def _nystrom_grad_imq_predict(x_query, x_inducing, alpha_m, epsilon):
    def get_query_row(xq, xo):
        kee = imq_kernel_elem(xq, xo, epsilon)
        ked = jax.grad(imq_kernel_elem, argnums=1)(xq, xo, epsilon)
        return jnp.concatenate([kee[None], ked])

    K_qm = vmap(vmap(get_query_row, (None, 0)), (0, None))(x_query, x_inducing)
    Q, M, D_plus_1 = K_qm.shape
    return K_qm.reshape(Q, M * D_plus_1) @ alpha_m


@jit
def _nystrom_grad_imq_var(x_query, x_inducing, W, epsilon):
    def get_query_row(xq, xo):
        kee = imq_kernel_elem(xq, xo, epsilon)
        ked = jax.grad(imq_kernel_elem, argnums=1)(xq, xo, epsilon)
        return jnp.concatenate([kee[None], ked])

    K_qm = vmap(vmap(get_query_row, (None, 0)), (0, None))(x_query, x_inducing)
    Q, M, D_plus_1 = K_qm.shape
    K_qm_flat = K_qm.reshape(Q, M * D_plus_1)
    var = (1.0 / epsilon) - jnp.sum((K_qm_flat @ W) * K_qm_flat, axis=1)
    return jnp.maximum(var, 0.0)


class NystromGradientIMQ(BaseGradientSurface):
    """Memory-efficient Nystrom-approximated gradient-enhanced IMQ surface.

    .. versionadded:: 1.1.0

    .. versionchanged:: 1.14.0
       The default ``epsilon`` is the median distance between inducing points.
       The default ``smoothing`` is None, which treats the data as exact.
       ``optimize=True`` fits ``epsilon`` and the noise on the inducing
       subset, as ``GradientIMQ`` does on all points, instead of being
       ignored.
       The ``seed`` argument picks the random inducing subset.
    """

    def __init__(
        self,
        x,
        y,
        gradients=None,
        n_inducing=300,
        nimags=None,
        smoothing=None,
        length_scale=None,
        optimize=True,
        seed=NYSTROM_RANDOM_SEED,
        **kwargs,
    ):
        """
        Initializes the Nystrom-approximated model.

        Args:
            x: Training inputs.
            y: Training values.
            gradients: Training gradients.
            n_inducing: Number of inducing points to sample.
            nimags: Path-based image count for structured sampling.
            smoothing: Noise variance of fixed fits, and the start and cap
                of optimized ones. None or zero means exact data.
            length_scale: Initial epsilon for IMQ.
            optimize: Whether to fit ``epsilon`` and the noise on the
                inducing subset.
            seed: Seed for the random inducing subset when ``nimags`` is unset.
        """
        self.n_inducing = n_inducing
        self.nimags = nimags
        self.seed = seed
        super().__init__(x, y, gradients, smoothing, length_scale, optimize, **kwargs)

    def _fit(self, smoothing, length_scale, optimize):
        N_total = self.x.shape[0]
        if N_total <= self.n_inducing:
            self.x_inducing = self.x
            self.y_full_inducing = self.y_full
        else:
            rng = np.random.RandomState(self.seed)
            if self.nimags is not None and self.nimags > 0:
                n_paths = N_total // self.nimags
                paths_to_sample = max(1, self.n_inducing // self.nimags)
                if n_paths > 1:
                    start_idx = max(0, n_paths - paths_to_sample)
                    path_indices = np.arange(start_idx, n_paths)
                else:
                    path_indices = np.array([0])
                idx = np.concatenate(
                    [
                        np.arange(p * self.nimags, (p + 1) * self.nimags)
                        for p in path_indices
                    ]
                )
                idx = idx[idx < N_total]
                self.x_inducing = self.x[idx]
                self.y_full_inducing = self.y_full[idx]
            else:
                idx = rng.choice(N_total, min(self.n_inducing, N_total), replace=False)
                self.x_inducing = self.x[idx]
                self.y_full_inducing = self.y_full[idx]

        if length_scale is None:
            init_epsilon = median_pairwise_distance(self.x_inducing)
        else:
            init_epsilon = length_scale
        K_mm = gradient_kernel_matrix(
            k_matrix_imq_grad_map, self.x_inducing, init_epsilon
        )
        init_noise = observation_noise(smoothing, K_mm)

        if optimize:
            start_noise = starting_noise(smoothing, K_mm)
            x0 = jnp.array([jnp.log(init_epsilon), jnp.log(start_noise)])

            def loss_fn(log_p):
                return negative_mll_imq_map(
                    log_p,
                    init_epsilon,
                    self.x_inducing,
                    self.y_full_inducing.flatten(),
                    self.D_plus_1,
                )

            log_params = minimize_log_parameters(loss_fn, x0)
            self.epsilon = float(jnp.exp(log_params[0]))
            # Same cap as GradientIMQ, applied on the inducing subset.
            self.noise = min(float(jnp.exp(log_params[1])), init_noise)
            if jnp.isnan(self.epsilon) or jnp.isnan(self.noise):
                self.epsilon, self.noise = init_epsilon, init_noise
        else:
            self.epsilon, self.noise = init_epsilon, init_noise

    def _solve(self):
        self.alpha_m, self.W = _stable_nystrom_grad_imq_solve(
            self.x, self.y_full, self.x_inducing, self.noise, self.epsilon
        )

    def _predict_chunk(self, chunk):
        return _nystrom_grad_imq_predict(
            chunk, self.x_inducing, self.alpha_m, self.epsilon
        )

    def _var_chunk(self, chunk):
        return _nystrom_grad_imq_var(chunk, self.x_inducing, self.W, self.epsilon)
