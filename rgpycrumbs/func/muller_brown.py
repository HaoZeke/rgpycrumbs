import numpy as np

from rgpycrumbs._numerics import exp_certified, exp_certified_slice


def _exp_any(arg):
    if np.ndim(arg) == 0:
        return exp_certified(float(arg))
    return exp_certified_slice(arg)


# Usage:
# x = np.linspace(-1.5, 1.2, 400)
# y = np.linspace(-0.2, 2.0, 400)
# X, Y = np.meshgrid(x, y)
# Z = muller_brown([X, Y])


def muller_brown(x):
    """Evaluate the Muller-Brown potential at position *x*.

    The Muller-Brown surface is a standard 2D test potential with three minima
    and two saddle points, commonly used for benchmarking path-finding and
    optimization algorithms.

    Args:
        x: Position as a 2-element sequence ``[x, y]``.  Each element may be a
            scalar or an array (for vectorized evaluation over a meshgrid).

    Returns:
        Potential energy value(s) at the given position(s).

    .. versionadded:: 0.0.1
    """
    A = [-200, -100, -170, 15]
    a = [-1, -1, -6.5, 0.7]
    b = [0, 0, 11, 0.6]
    c = [-10, -10, -6.5, 0.7]
    x0 = [1, 0, -0.5, -1]
    y0 = [0, 0.5, 1.5, 1]

    value = 0.0
    for i in range(4):
        dx = x[0] - x0[i]
        dy = x[1] - y0[i]
        value = value + A[i] * _exp_any(a[i] * dx**2 + b[i] * dx * dy + c[i] * dy**2)
    return value


def muller_brown_gradient(x):
    """Compute the analytical gradient of the Muller-Brown potential at *x*.

    Args:
        x: Position as a 2-element array ``[x, y]``.

    Returns:
        numpy.ndarray: Gradient vector ``[dV/dx, dV/dy]``.

    .. versionadded:: 0.0.1
    """
    A = [-200, -100, -170, 15]
    a = [-1, -1, -6.5, 0.7]
    b = [0, 0, 11, 0.6]
    c = [-10, -10, -6.5, 0.7]
    x0 = [1, 0, -0.5, -1]
    y0 = [0, 0.5, 1.5, 1]

    dfdx = 0.0
    dfdy = 0.0
    for i in range(4):
        dx = x[0] - x0[i]
        dy = x[1] - y0[i]
        exp_term = A[i] * _exp_any(a[i] * dx**2 + b[i] * dx * dy + c[i] * dy**2)
        dfdx = dfdx + (2 * a[i] * dx + b[i] * dy) * exp_term
        dfdy = dfdy + (b[i] * dx + 2 * c[i] * dy) * exp_term
    return np.array([dfdx, dfdy])
