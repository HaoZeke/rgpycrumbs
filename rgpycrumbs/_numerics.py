# SPDX-License-Identifier: MIT
"""Norms, angles, dot products and sums with controlled rounding.

``rgsafemath`` owns these kernels. Where its compiled module cannot be
imported, :mod:`rgpycrumbs._numpy_kernels` supplies the same names. Every
other module imports them from here, so the package makes the choice once.
``BACKEND`` names the library in use.
"""

try:
    import rgsafemath as _kernels

    BACKEND = "rgsafemath"
except ImportError:
    from rgpycrumbs import _numpy_kernels as _kernels

    BACKEND = "numpy"

__all__ = [
    "BACKEND",
    "angle_rad",
    "asin_certified",
    "blue_norm2",
    "blue_norm2_rows",
    "cos_certified",
    "dot2",
    "exp_certified",
    "exp_certified_slice",
    "gauss_jacobi",
    "hypot_certified",
    "ln_certified",
    "ln_certified_slice",
    "log1mexp",
    "log1mexp_slice",
    "log10_certified",
    "repro_sum",
    "sin_certified",
]

angle_rad = _kernels.angle_rad
asin_certified = _kernels.asin_certified
blue_norm2 = _kernels.blue_norm2
blue_norm2_rows = _kernels.blue_norm2_rows
cos_certified = _kernels.cos_certified
dot2 = _kernels.dot2
exp_certified = _kernels.exp_certified
exp_certified_slice = _kernels.exp_certified_slice
hypot_certified = _kernels.hypot_certified
ln_certified = _kernels.ln_certified
ln_certified_slice = _kernels.ln_certified_slice
log1mexp = _kernels.log1mexp
log1mexp_slice = _kernels.log1mexp_slice
log10_certified = _kernels.log10_certified
repro_sum = _kernels.repro_sum
sin_certified = _kernels.sin_certified


def gauss_jacobi(npts, alpha, beta):
    """Nodes and weights for ``(1 - x)**alpha * (1 + x)**beta`` on [-1, 1].

    ``gauss-jacobi-quad`` owns this rule. It loads on the first call, because
    few programs integrate.
    """
    try:
        from gauss_jacobi_quad import gauss_jacobi as rule  # noqa: PLC0415
    except ImportError:
        from rgpycrumbs._numpy_kernels import gauss_jacobi as rule  # noqa: PLC0415
    return rule(npts, alpha, beta)
