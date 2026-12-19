import numpy as np


def spline_interp(x, y, num=None, knots=3):
    """Interpolate using B-splines.

    Fits a B-spline representation to the data ``(x, y)`` and evaluates it on
    a uniformly spaced grid.

    Parameters
    ----------
    x
        Strictly increasing one-dimensional sample coordinates.
    y
        One value per coordinate in ``x``.
    num
        Number of evaluation points. The default ``(len(x) - 1) * knots + 1``
        divides the mean spacing by the degree of the spline. For uniformly
        spaced samples the grid includes every sample. For an odd degree,
        such as the cubic default, each interval has the ``knots + 1`` values
        needed to determine its polynomial.
    knots
        Spline degree, passed as ``k`` to ``scipy.interpolate.splrep``.
        The default degree is three.

    Returns
    -------
    tuple
        ``(x_fine, y_fine)`` where ``x_fine`` is a uniform grid of length
        ``num`` spanning ``[x.min(), x.max()]`` and ``y_fine`` is the spline
        evaluated on that grid.

    Raises
    ------
    ValueError
        If either input is not a vector, their lengths differ, a value is
        not finite, ``x`` is not strictly increasing, there are too few
        samples for the degree, or ``num`` is less than one.

    .. versionadded:: 1.0.0
    .. versionchanged:: 1.14.0
       Inputs are validated before SciPy sees them, and lists are accepted.
       A repeated *x* used to return all-NaN values.
       *num* defaults to a grid derived from the samples instead of 100
       points, which dropped detail from inputs with more samples than that.
    """
    from rgpycrumbs._aux import ensure_import

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be one-dimensional")
    if x.size != y.size:
        raise ValueError(f"x and y differ in length: {x.size} != {y.size}")
    if x.size <= knots:
        raise ValueError(
            f"a degree {knots} spline needs more than {knots} samples, got {x.size}"
        )
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x and y must be finite")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x must be strictly increasing")
    if num is None:
        num = (x.size - 1) * knots + 1
    elif num < 1:
        raise ValueError(f"num must be at least 1, got {num}")

    scipy_interp = ensure_import("scipy.interpolate")
    spl = scipy_interp.splrep(x, y, k=knots)
    x_fine = np.linspace(x.min(), x.max(), num=num)
    y_fine = scipy_interp.splev(x_fine, spl)
    return x_fine, y_fine
