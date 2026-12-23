# SPDX-License-Identifier: MIT
"""Constants, moments of inertia and crossover shared by the rate programs."""

import json
import math

import numpy as np
import pytest

from rgpycrumbs import _constants as si
from rgpycrumbs._aux import json_default
from rgpycrumbs.kinetics import (
    crossover_temperature,
    log_finite_bead_partition,
    log_inertia_det,
)

#: Unit roundoff of a double.
U = 2.0**-53
#: hbar in (u eV)**0.5 angstrom, the value a calculation in these units takes.
HBAR = si.HBAR / (si.ELECTRON_VOLT * si.TIME_UNIT)
#: h c / k_B in cm K (CODATA 2022, ten digits).
SECOND_RADIATION = 1.438776877
#: Bound for the logarithm of three moments. Each moment adds fewer than 40
#: products of rounded coordinates, and the largest one is less than ten times
#: the smallest: 3 * 10 * 40 U.
INERTIA_ERROR = 1200 * U


@pytest.mark.interpolation
def test_constants_are_the_codata_2022_values():
    # SciPy 1.15 is the first release with the 2022 adjustment.
    from scipy import constants

    assert si.PLANCK == constants.h
    assert si.BOLTZMANN == constants.Boltzmann
    assert si.ELECTRON_VOLT == constants.electron_volt
    assert si.LIGHT_SPEED_CM == 100 * constants.c
    assert si.ATOMIC_MASS == constants.value("atomic mass constant")
    assert si.HARTREE == constants.value("Hartree energy")
    assert si.HBAR == pytest.approx(constants.hbar, rel=2 * U, abs=0)


@pytest.mark.pure
def test_unit_mass_at_unit_speed_carries_one_electronvolt():
    # Two quotients, a square root, a square and a product round once each,
    # and the square doubles the error of the speed.
    speed = 1e-10 / si.TIME_UNIT
    energy = si.ATOMIC_MASS * speed**2 / si.ELECTRON_VOLT
    assert energy == pytest.approx(1.0, rel=10 * U, abs=0)


@pytest.mark.pure
def test_wavenumber_gives_the_quantum_of_a_mode():
    # The energy hbar omega is h c nu, and 1 eV is 8065.543937 cm^-1.
    assert HBAR * si.WAVENUMBER * 8065.543937 == pytest.approx(1.0, rel=1e-10, abs=0)


@pytest.mark.pure
def test_crossover_is_where_the_thermal_action_is_one_turn():
    crossover = crossover_temperature(-1000.0)
    assert crossover == pytest.approx(
        1000 * SECOND_RADIATION / (2 * math.pi), rel=1e-9, abs=0
    )
    assert crossover_temperature(1000.0) == crossover
    quantum = HBAR * si.WAVENUMBER * 1000.0
    thermal = si.BOLTZMANN * crossover / si.ELECTRON_VOLT
    assert quantum / thermal == pytest.approx(2 * math.pi, rel=20 * U, abs=0)


@pytest.mark.pure
@pytest.mark.parametrize("wavenumber", [0.0, math.nan, -math.inf])
def test_crossover_needs_an_unstable_mode(wavenumber):
    with pytest.raises(ValueError, match="finite nonzero wavenumber"):
        crossover_temperature(wavenumber)


def octahedron(a, b, c, mass):
    """Equal masses at ``+-a x``, ``+-b y`` and ``+-c z``, with their moments."""
    arms = np.diag([a, b, c])
    squares = np.square([a, b, c])
    return (
        np.concatenate((arms, -arms)),
        np.full(6, mass),
        2 * mass * (squares.sum() - squares),
    )


def rotation(axis, angle):
    """Rotation matrix from Rodrigues' formula."""
    x, y, z = np.asarray(axis) / math.hypot(*axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


@pytest.mark.pure
def test_inertia_determinant_is_the_same_in_every_frame():
    positions, masses, moments = octahedron(1.0, 1.5, 2.5, 3.0)
    expected = math.fsum(map(math.log, moments))
    turned = positions @ rotation([1.0, -2.0, 0.5], 0.7) + [4.0, -3.0, 2.0]
    for frame in (positions, turned):
        assert log_inertia_det(frame, masses) == pytest.approx(
            expected, rel=0, abs=INERTIA_ERROR
        )


@pytest.mark.pure
def test_ring_inertia_is_the_mean_over_its_beads():
    positions, masses, moments = octahedron(1.0, 1.5, 2.5, 3.0)
    scales = np.array([0.5, 1.0, 1.5, 2.0])
    ring = scales[:, None, None] * positions
    expected = math.fsum(map(math.log, moments * np.mean(scales**2)))
    measured = log_inertia_det(ring, masses)
    assert measured == pytest.approx(expected, rel=0, abs=INERTIA_ERROR)
    # A level file stores each bead as one row of coordinates.
    assert log_inertia_det(ring.reshape(4, -1), masses) == measured


@pytest.mark.pure
def test_inertia_of_a_planar_molecule_about_its_centre_of_mass():
    # The moment normal to the plane is the sum of the two in the plane.
    masses = np.array([1.0, 35.0, 2.0])
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    x, y = (positions - masses @ positions / masses.sum())[:, :2].T
    xx, yy, xy = masses @ x**2, masses @ y**2, masses @ (x * y)
    expected = math.log(xx * yy - xy**2) + math.log(xx + yy)
    assert log_inertia_det(positions, masses) == pytest.approx(
        expected, rel=0, abs=INERTIA_ERROR
    )


@pytest.mark.pure
@pytest.mark.parametrize("axis", [(1, 0, 0), (1, 1, 1), (0.3, -0.7, 0.2), (7, 0.1, -3)])
def test_linear_molecule_lacks_a_third_moment_along_any_axis(axis):
    # Off a coordinate axis the vanishing moment is a rounding error of either sign.
    positions = np.outer([0.0, 1.13, 2.31], axis)
    with pytest.raises(ValueError, match="nonlinear molecule"):
        log_inertia_det(positions, [15.995, 12.0, 31.972])


@pytest.mark.pure
def test_undefined_coordinates_have_no_moments():
    with pytest.raises(ValueError, match="nonlinear molecule"):
        log_inertia_det([[0, 0, 0], [math.nan, 1, 0], [0, 1, 1]], [1.0, 12.0, 16.0])


@pytest.mark.pure
def test_vibrational_partition_approaches_the_oscillator_quadratically():
    # P asinh(x / 2P) = x / 2 - x**3 / (48 P**2) (1 - 9 (x / 2P)**2 / 20 + ...),
    # so the ring exceeds the oscillator by coth(x / 2) x**3 / (48 P**2).
    temperature, beads = 300.0, 1024
    wavenumbers = np.array([500.0, 1600.0, 3000.0])
    thermal = si.BOLTZMANN * temperature / si.ELECTRON_VOLT
    quanta = HBAR * si.WAVENUMBER * wavenumbers / thermal
    np.testing.assert_allclose(
        quanta, SECOND_RADIATION * wavenumbers / temperature, rtol=1e-9, atol=0
    )
    oscillator = -math.fsum(math.log(2 * math.sinh(x / 2)) for x in quanta)
    leading = math.fsum(x**3 / math.tanh(x / 2) for x in quanta) / (48 * beads**2)
    excess = log_finite_bead_partition(quanta, beads) - oscillator
    relative = 0.45 * (quanta.max() / (2 * beads)) ** 2
    assert excess == pytest.approx(leading, rel=1.01 * relative, abs=0)


@pytest.mark.pure
def test_json_default_writes_numpy_scalars_and_rejects_the_rest():
    row = {"rate": np.float32(0.5), "beads": np.int64(3), "ok": np.bool_(True)}
    text = json.dumps(row, default=json_default)
    assert json.loads(text) == {"rate": 0.5, "beads": 3, "ok": True}
    for value in (np.arange(2), {1}):
        with pytest.raises(TypeError, match="not JSON serializable"):
            json.dumps(value, default=json_default)
