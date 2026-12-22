# SPDX-License-Identifier: MIT
"""Norms, angles, dot products and sums with controlled rounding.

``rgsafemath`` owns these kernels. Where its compiled module cannot be
imported, :mod:`rgpycrumbs._numpy_kernels` supplies the same names. Every
other module imports them from here, so the package makes the choice once.
``BACKEND`` names the library in use.
"""

try:
    from rgsafemath import (
        angle_rad,
        blue_norm2,
        blue_norm2_rows,
        dot2,
        log1mexp,
        repro_sum,
    )

    BACKEND = "rgsafemath"
except ImportError:
    from rgpycrumbs._numpy_kernels import (
        angle_rad,
        blue_norm2,
        blue_norm2_rows,
        dot2,
        log1mexp,
        repro_sum,
    )

    BACKEND = "numpy"

__all__ = [
    "BACKEND",
    "angle_rad",
    "blue_norm2",
    "blue_norm2_rows",
    "dot2",
    "log1mexp",
    "repro_sum",
]
