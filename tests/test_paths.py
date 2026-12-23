# SPDX-License-Identifier: MIT
"""Closed forms and an independent solution for lengths, tangents and rotations."""

import math

import numpy as np
import pytest

from rgpycrumbs._paths import (
    path_lengths,
    phase_derivative,
    proper_rotation,
    row_dots,
    unit_rows,
    uphill_tangents,
)

pytestmark = pytest.mark.pure

UNIT = 2.0**-53  # Largest relative error of one rounded binary64 operation.


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_path_lengths_weigh_displacements(scale):
    # Weights 1 and 2 turn the steps (3, 2) and (0, 6) into lengths 5 and 12.
    points = np.array([[0.0, 0.0], [3.0, 2.0], [3.0, 8.0]])
    with np.errstate(over="raise", under="raise"):
        lengths = path_lengths(scale * points, [1.0, 2.0])
    # Scaling rounds once, a norm of two entries twice, the sum and the
    # expected value once each.
    np.testing.assert_allclose(lengths, scale * np.array([0, 5, 17]), rtol=5 * UNIT)


def test_path_lengths_ignore_a_common_origin():
    points = np.array([[0.0, 0.0], [3.0, 2.0], [3.0, 8.0]])
    np.testing.assert_array_equal(path_lengths(points + 2.0**40, [1.0, 2.0]), [0, 5, 17])
    np.testing.assert_array_equal(path_lengths(points[:1]), [0.0])
    assert path_lengths(points[:0]).shape == (0,)


@pytest.mark.parametrize("energy_scale", [1e-200, 1.0, 1e200])
@pytest.mark.parametrize("chord_scale", [1e-100, 1.0, 1e200])
@pytest.mark.parametrize(
    ("energy", "direction"),
    [
        # A slope takes the chord to its higher neighbour.
        ([0, 1, 3], [0, 1]),
        ([3, 1, 0], [1, 0]),
        # At a maximum and at a minimum the larger energy difference goes to
        # the side of the higher neighbour.
        ([0, 3, 1], [2, 3]),
        ([1, 3, 0], [3, 2]),
        ([3, 0, 1], [3, 1]),
        ([1, 0, 3], [1, 3]),
        # One level neighbour joins the slope and the extremum continuously.
        ([0, 1, 1], [0, 1]),
        ([1, 1, 0], [1, 0]),
        # Equal neighbours give the secant, on a plateau as well.
        ([0, 2, 0], [1, 1]),
        ([2, 0, 2], [1, 1]),
        ([1, 1, 1], [1, 1]),
    ],
)
def test_uphill_tangent_at_every_kind_of_image(
    energy, direction, chord_scale, energy_scale
):
    chords = chord_scale * np.array([[1.0, 0.0], [0.0, 1.0]])
    with np.errstate(over="raise", under="raise", invalid="raise"):
        first, middle, last = uphill_tangents(chords, energy_scale * np.array(energy))
    # The ratio of two rounded differences carries five units, the scaled
    # chords one, and the norm and the division three.
    np.testing.assert_allclose(
        middle, np.array(direction) / math.hypot(*direction), rtol=10 * UNIT
    )
    np.testing.assert_allclose(first, [1, 0], rtol=3 * UNIT)
    np.testing.assert_allclose(last, [0, 1], rtol=3 * UNIT)


def test_uphill_tangents_reverse_with_the_path():
    rng = np.random.default_rng(8)
    chords = rng.standard_normal((40, 9))
    energy = rng.integers(-3, 4, 41).astype(float)  # Many ties and extrema.
    np.testing.assert_array_equal(
        uphill_tangents(-chords[::-1], energy[::-1]),
        -uphill_tangents(chords, energy)[::-1],
    )


def test_an_image_without_a_direction_is_refused():
    there_and_back = np.array([[1.0, 0.0], [-1.0, 0.0]])
    with pytest.raises(ValueError, match="vanishing tangent"):
        uphill_tangents(there_and_back, [0.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="vanishing tangent"):
        uphill_tangents(np.eye(2), [0.0, math.nan, 0.0])
    with pytest.raises(ValueError, match="one energy per image"):
        uphill_tangents(np.eye(2), [0.0, 1.0])


def test_unit_rows_keep_both_ends_of_the_exponent_range():
    rows = np.array([[3e-200, 4e-200], [-4e200, 3e200]])
    with np.errstate(over="raise", under="raise"):
        unit = unit_rows(rows)
    np.testing.assert_allclose(unit, [[0.6, 0.8], [-0.8, 0.6]], rtol=2e-15, atol=0)
    for row in ([0.0, 0.0], [math.nan, 1.0], [math.inf, 1.0]):
        with pytest.raises(ValueError, match="vanishing tangent"):
            unit_rows(np.vstack([rows, row]))


def test_row_dots_survive_cancellation():
    left = np.array([[1e16, 1.0, -1e16], [1.0, 2.0, 3.0]])
    np.testing.assert_array_equal(row_dots(left, np.ones((2, 3))), [1.0, 6.0])
    assert row_dots(np.empty((0, 3)), np.empty((0, 3))).shape == (0,)
    with pytest.raises(ValueError, match="shorter"):
        row_dots(left, np.ones((1, 3)))


def _rotation(quaternion):
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _largest_overlap(moving, reference):
    """Largest sum of ``(moving @ R) * reference`` over all proper rotations.

    It is the largest eigenvalue of Horn's matrix for unit quaternions
    (J. Opt. Soc. Am. A 4, 629 (1987), doi:10.1364/JOSAA.4.000629).
    """
    m = moving.T @ reference
    horn = np.empty((4, 4))
    horn[0, 0] = np.trace(m)
    horn[0, 1:] = horn[1:, 0] = [
        m[1, 2] - m[2, 1],
        m[2, 0] - m[0, 2],
        m[0, 1] - m[1, 0],
    ]
    horn[1:, 1:] = m + m.T - np.trace(m) * np.eye(3)
    return np.linalg.eigvalsh(horn)[-1]


def _cloud(rng, atoms):
    cloud = rng.standard_normal((atoms, 3))
    return cloud - cloud.mean(axis=0)


@pytest.mark.parametrize("atoms", [4, 12, 60])
def test_proper_rotation_recovers_a_turn(atoms):
    rng = np.random.default_rng(atoms)
    for _ in range(50):
        cloud = _cloud(rng, atoms)
        turn = _rotation(rng.standard_normal(4))
        fitted = proper_rotation(cloud, cloud @ turn)
        size = np.sum(cloud**2)
        _, second, third = np.linalg.svd(cloud.T @ cloud, compute_uv=False)
        # Write the covariance as M = P S Q^T. To first order an error E in it
        # turns the rotation by W with (s_i + s_j) W_ij = E_ij - E_ji, so
        # |W| <= 2 |E| / (s_2 + s_3). The products round E by atoms units of
        # size, the turned cloud by 6 and the decomposition by about 30. The
        # quaternion and the last product add 20 units to the rotation itself.
        bound = (2 * (atoms + 36) * size / (second + third) + 20) * UNIT
        assert np.linalg.norm(fitted - turn) <= bound


@pytest.mark.parametrize("shape", ["mirrored", "planar", "unrelated"])
def test_proper_rotation_is_the_best_one(shape):
    rng = np.random.default_rng(5)
    for _ in range(50):
        cloud = _cloud(rng, 7)
        other = cloud @ np.diag([1.0, 1.0, -1.0]) @ _rotation(rng.standard_normal(4))
        if shape == "planar":
            cloud[:, 2] = 0.0
            other = cloud @ _rotation(rng.standard_normal(4))
        elif shape == "unrelated":
            other = _cloud(rng, 7)
        fitted = proper_rotation(cloud, other)
        assert np.linalg.det(fitted) == pytest.approx(1.0, abs=60 * UNIT)
        # The overlap is stationary at the best rotation. Its error is that of
        # 21 products and their sum and of one symmetric eigenvalue.
        bound = 80 * UNIT * np.linalg.norm(cloud) * np.linalg.norm(other)
        assert np.sum((cloud @ fitted) * other) == pytest.approx(
            _largest_overlap(cloud, other), abs=bound
        )


@pytest.mark.parametrize("beads", [15, 16])
def test_phase_derivative_of_trigonometric_paths(beads):
    order = np.array([1, 2, 7])
    turn = 2 * np.pi * ((np.arange(beads)[:, None] * order) % beads) / beads
    samples = np.cos(turn) + 0.5 * np.sin(turn)
    expected = 2 * np.pi * order * (0.5 * np.cos(turn) - np.sin(turn))
    # In the 2-norm of one column the samples carry about 25 sqrt(beads) units
    # and each of the two transforms 8 log2(beads) units per unit of norm.
    # The derivative multiplies them by at most pi beads.
    bound = (25 + 16 * math.log2(beads)) * UNIT * np.pi * beads * math.sqrt(beads)
    np.testing.assert_allclose(phase_derivative(samples), expected, rtol=0, atol=bound)


def test_phase_derivative_drops_the_nyquist_cosine_and_the_origin():
    alternating = np.array([1.0, -1.0] * 8)[:, None]
    np.testing.assert_allclose(phase_derivative(alternating), 0, atol=1e-13)
    # On a dyadic grid the shifted samples keep all their digits.
    path = np.rint(np.random.default_rng(1).standard_normal((9, 2)) * 2**20) / 2**20
    np.testing.assert_array_equal(
        phase_derivative(path + 2.0**20), phase_derivative(path)
    )
