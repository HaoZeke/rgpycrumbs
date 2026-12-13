"""Energy interpolation for projections with little off-path information."""

import numpy as np

from rgpycrumbs import please_cite


class InverseDistanceSurface:
    """Shepard interpolation with inverse squared Euclidean distances.

    The prediction is a convex combination of the observed energies. Coincident
    samples at a query point contribute their arithmetic mean. This describes
    the observations in a projection, without extrapolating their derivatives
    or estimating a predictive variance. The shared surface interface accepts
    smoothing and optimization options, neither of which changes the weights.
    """

    def __init__(self, x_obs, y_obs, *, smoothing=None, optimize=False):
        # The common model interface accepts both options, but IDW has no fit.
        del smoothing, optimize
        self.x = np.array(x_obs, dtype=float, copy=True)
        self.y = np.array(y_obs, dtype=float, copy=True)
        if self.x.ndim != 2 or not self.x.size or self.y.shape != (len(self.x),):
            raise ValueError("Expected (n, d) coordinates and n scalar energies")
        if not (np.isfinite(self.x).all() and np.isfinite(self.y).all()):
            raise ValueError("Expected finite coordinates and energies")

    def __call__(self, points):
        """Evaluate points in batches with a bounded distance matrix."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != self.x.shape[1]:
            raise ValueError("Query points must match the coordinate dimension")
        if not np.isfinite(points).all():
            raise ValueError("Expected finite query points")

        out = np.empty(len(points))
        batch = max(1, 1_000_000 // len(self.x))
        for start in range(0, len(points), batch):
            block = points[start : start + batch]
            # Accumulate one coordinate at a time. This bounds scratch space
            # independently of dimension and preserves very short distances.
            distances = np.zeros((len(block), len(self.x)))
            for axis, sites in enumerate(self.x.T):
                offset = block[:, axis, None] - sites
                np.hypot(distances, offset, out=distances)
            # Scale by the smallest distance before squaring. At a sample
            # this assigns zero to all other sites, even for exact repeats.
            nearest = distances.min(axis=1, keepdims=True)
            exact = distances == 0
            np.divide(nearest, distances, out=distances, where=~exact)
            distances[exact] = 1.0
            weights = np.square(distances, out=distances)
            weights /= weights.sum(axis=1, keepdims=True)
            out[start : start + len(block)] = weights @ self.y
        please_cite("inverse_distance")
        return np.clip(out, self.y.min(), self.y.max(), out=out)
