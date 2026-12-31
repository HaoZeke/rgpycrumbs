# SPDX-License-Identifier: MIT
"""NumPy versions of the ``rgsafemath`` kernels this package calls.

:mod:`rgpycrumbs._numerics` loads them when the compiled library cannot be
imported. Names, argument shapes, errors and special values are those of the
compiled kernels. ``tests/test_numerics_fallback.py`` holds both to the same
rounding bounds.
"""

import math
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike


def blue_norm2_rows(x: ArrayLike) -> np.ndarray:
    """Euclidean norm along the last axis.

    Each row is scaled by the power of two of its largest entry, so no square
    overflows or underflows (Blue, ACM Trans. Math. Softw. 4, 15 (1978),
    doi:10.1145/355769.355771).
    """
    rows = np.asarray(x, dtype=float)
    if rows.ndim == 0:
        raise ValueError("expected an array with a component axis")
    if rows.shape[-1] == 0:
        return np.zeros(rows.shape[:-1])
    with np.errstate(all="ignore"):
        largest = np.abs(rows).max(axis=-1)
        power = np.frexp(largest)[1]
        scaled = np.ldexp(rows, -power[..., None])
        norms = np.ldexp(np.sqrt(np.square(scaled).sum(axis=-1)), power)
    return np.where(np.isfinite(largest), norms, largest)


def blue_norm2(x: ArrayLike) -> float:
    """Euclidean norm of all entries."""
    return float(blue_norm2_rows(np.asarray(x, dtype=float).reshape(1, -1))[0])


def repro_sum(xs: ArrayLike) -> float:
    """Correctly rounded sum, which no reordering of the terms can change."""
    terms = np.asarray(xs, dtype=float).ravel()
    special = terms[~np.isfinite(terms)]
    if special.size:
        with np.errstate(invalid="ignore"):
            return float(special.sum())
    try:
        return math.fsum(terms)
    except OverflowError:  # A partial sum left the range. The total may not.
        total = sum(map(Fraction, terms.tolist()))
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


def _paired(x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    a, b = (np.asarray(v, dtype=float).ravel() for v in (x, y))
    if a.size != b.size:
        raise ValueError(
            f"x and y must have the same number of elements, got {a.size} and {b.size}"
        )
    return a, b


def _halves(significand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two parts of at most 26 bits that add up to the 53-bit significand."""
    high = np.rint(significand * 2.0**26) / 2.0**26
    return high, significand - high


def dot2(x: ArrayLike, y: ArrayLike) -> float:
    """Dot product without rounding error in the products or their sum.

    Splitting each significand into halves of 26 bits makes the four partial
    products exact (Dekker, Numer. Math. 18, 224 (1971),
    doi:10.1007/BF01397083). The compiled kernel is the Dot2 of Ogita, Rump
    and Oishi (SIAM J. Sci. Comput. 26, 1955 (2005), doi:10.1137/030601818),
    whose result is as good as one computed in twice the precision.
    An infinite term keeps its sign. Opposite infinities and zero times
    infinity give NaN. Finite products may cancel even when they overflow.
    """
    a, b = _paired(x, y)
    exceptional = ~(np.isfinite(a) & np.isfinite(b))
    if exceptional.any():
        with np.errstate(invalid="ignore"):
            return float((a[exceptional] * b[exceptional]).sum())
    (mantissa_a, power_a), (mantissa_b, power_b) = np.frexp(a), np.frexp(b)
    with np.errstate(all="ignore"):
        products = [
            np.ldexp(left * right, power_a + power_b)
            for left in _halves(mantissa_a)
            for right in _halves(mantissa_b)
        ]
    total = repro_sum(np.concatenate(products))
    if math.isfinite(total):
        return total

    # A partial product exceeded the range. Sum before rounding to binary64.
    exact = sum(
        Fraction(x) * Fraction(y) for x, y in zip(a.tolist(), b.tolist(), strict=True)
    )
    try:
        return float(exact)
    except OverflowError:
        return math.inf if exact > 0 else -math.inf


def log1mexp(a: float) -> float:
    """``log(1 - exp(-a))`` for ``a >= 0``, accurate at both ends.

    The two forms change places at ``log(2)`` (Mächler 2012,
    https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf).
    """
    value = float(a)
    if math.isnan(value) or value < 0:
        return math.nan
    if value == 0:
        return -math.inf
    if value <= math.log(2):
        return math.log(-math.expm1(-value))
    return math.log1p(-math.exp(-value))


def log1mexp_slice(xs: ArrayLike, *, out: np.ndarray | None = None) -> np.ndarray:
    """Elementwise ``log1mexp`` preserving array shape."""
    arr = np.asarray(xs, dtype=float)
    flat = np.fromiter(map(log1mexp, arr.ravel()), dtype=float, count=arr.size).reshape(
        arr.shape
    )
    if out is not None:
        np.copyto(out, flat)
        return out
    return flat


def exp_certified(x: float) -> float:
    """Exponential ``exp(x)`` with IEEE 754 overflow and special values."""
    with np.errstate(all="ignore"):
        return float(np.exp(float(x)))


def exp_certified_slice(xs: ArrayLike, *, out: np.ndarray | None = None) -> np.ndarray:
    """Elementwise ``exp_certified`` preserving array shape."""
    arr = np.asarray(xs, dtype=float)
    with np.errstate(all="ignore"):
        return np.exp(arr, out=out)


def ln_certified(x: float) -> float:
    """Natural logarithm ``ln(x)`` with IEEE 754 special values."""
    with np.errstate(all="ignore"):
        return float(np.log(float(x)))


def ln_certified_slice(xs: ArrayLike, *, out: np.ndarray | None = None) -> np.ndarray:
    """Elementwise ``ln_certified`` preserving array shape."""
    arr = np.asarray(xs, dtype=float)
    with np.errstate(all="ignore"):
        return np.log(arr, out=out)


def log10_certified(x: float) -> float:
    """Base-10 logarithm ``log10(x)`` with IEEE 754 special values."""
    with np.errstate(all="ignore"):
        return float(np.log10(float(x)))


def asin_certified(x: float) -> float:
    """Arc sine ``asin(x)`` in radians with IEEE 754 special values."""
    with np.errstate(all="ignore"):
        return float(np.arcsin(float(x)))


def sin_certified(x: float) -> float:
    """Sine ``sin(x)`` in radians with IEEE 754 special values."""
    with np.errstate(all="ignore"):
        return float(np.sin(float(x)))


def cos_certified(x: float) -> float:
    """Cosine ``cos(x)`` in radians with IEEE 754 special values."""
    with np.errstate(all="ignore"):
        return float(np.cos(float(x)))


def hypot_certified(x: float, y: float) -> float:
    """``sqrt(x**2 + y**2)`` without intermediate overflow or underflow."""
    return math.hypot(float(x), float(y))


def angle_rad(x: ArrayLike, y: ArrayLike) -> float:
    """Angle between two vectors, accurate near zero and near pi.

    ``2 atan2(|u - v|, |u + v|)`` for unit vectors ``u`` and ``v`` (Kahan 2006,
    https://people.eecs.berkeley.edu/~wkahan/Mindless.pdf, section 12). The
    arccosine of a dot product loses half the digits at both ends.
    """
    units = []
    for vector in _paired(x, y):
        largest = np.abs(vector).max(initial=0.0)
        if not 0 < largest < math.inf:
            return math.nan
        scaled = np.ldexp(vector, -np.frexp(largest)[1])
        units.append(scaled / blue_norm2(scaled))
    u, v = units
    return 2 * math.atan2(blue_norm2(u - v), blue_norm2(u + v))


def gauss_jacobi(npts: int, alpha: float, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights for ``(1 - x)**alpha * (1 + x)**beta`` on [-1, 1].

    The nodes are the eigenvalues of the tridiagonal matrix of the Jacobi
    recurrence. The first components of its eigenvectors give the weights
    (Golub and Welsch, Math. Comp. 23, 221 (1969),
    doi:10.1090/S0025-5718-69-99647-1).
    """
    if npts < 1:
        raise RuntimeError("npts must be positive")
    for name, exponent in (("alpha", alpha), ("beta", beta)):
        if not exponent > -1:
            raise RuntimeError(f"{name} must be greater than -1")
    k = np.arange(1, npts, dtype=float)
    s = 2 * k + alpha + beta
    diagonal = (beta - alpha) * (beta + alpha) / (s * (s + 2))
    # This ratio is one at k = 1, also for alpha + beta = -1, where it is 0 / 0.
    ratio = np.r_[1.0, (k[1:] + alpha + beta) / (s[1:] - 1)][: k.size]
    below = np.sqrt(4 * k * (k + alpha) * (k + beta) * ratio / (s**2 * (s + 1)))
    first = (beta - alpha) / (alpha + beta + 2)
    # eigh reads the lower triangle.
    nodes, vectors = np.linalg.eigh(np.diag(np.r_[first, diagonal]) + np.diag(below, -1))
    total = 2 ** (alpha + beta + 1) * math.gamma(alpha + 1) * math.gamma(beta + 1)
    return nodes, total / math.gamma(alpha + beta + 2) * vectors[0] ** 2
