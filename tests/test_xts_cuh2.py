"""CuH2 projection works without a potential, a repository or a display."""

import numpy as np
import pytest

from rgpycrumbs.xts.saddle.cuh2 import iteration_bands, prepare_scatter_points


def test_constant_and_moving_slab():
    xyz = np.array([[0, 0, 2], [0, 0, 1], [1, 0, 2]], dtype=float)
    atoms = SimpleAtoms(xyz)
    pair = np.array([[0, 0, 2, 1, 0, 2], [0, 0, 4, 2, 0, 4]])
    np.testing.assert_allclose(prepare_scatter_points(pair, atoms), [[1, 1], [2, 3]])
    frames = np.stack((xyz, xyz + [0, 0, 1]))
    np.testing.assert_allclose(prepare_scatter_points(frames, atoms), [[1, 1], [1, 1]])
    with pytest.raises(ValueError, match="Cartesian"):
        prepare_scatter_points(pair[:, :3], atoms)


class SimpleAtoms:
    numbers = np.array([1, 29, 1])

    def __init__(self, xyz):
        self.positions = xyz

    def __len__(self):
        return len(self.positions)


def test_iteration_count_depends_on_image_count():
    rows = [f"Iteration {i}: [0, 0, 2, 1, 0, {i}]" for i in range(8)]
    assert iteration_bands(rows, 4).shape == (2, 4, 6)
    with pytest.raises(ValueError, match="whole bands"):
        iteration_bands(rows, 3)
