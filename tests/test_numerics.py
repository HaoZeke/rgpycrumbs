# SPDX-License-Identifier: MIT
"""Analytic checks for harmonic rates, path projections and atomic displacements."""

import math

import numpy as np
import pytest

from rgpycrumbs.kinetics import harmonic_log_rates, log_finite_bead_partition


@pytest.mark.interpolation
def test_shared_modes_cancel_before_rounding():
    from scipy.constants import Boltzmann, c, electron_volt, h

    # Identical spectator modes cancel. The remaining oscillator has a
    # closed form even when a spectator's zero-point term exceeds 2**53.
    temperature = np.array([[100.0, 300.0], [600.0, 1200.0]])
    rates = harmonic_log_rates(
        [1e23, 250.0, 1e-12], [1e-12, -80.0, 1e23], 0.02, temperature
    )
    kt = Boltzmann * temperature
    frequency = 250.0 * 100.0 * c
    barrier = 0.02 * electron_volt / kt
    expected = (
        np.log(kt / h) + np.log(2.0 * np.sinh(h * frequency / (2.0 * kt))) - barrier
    )
    np.testing.assert_allclose(rates.classical, math.log(frequency) - barrier, rtol=2e-15)
    np.testing.assert_allclose(rates.quasi_quantum, expected, rtol=2e-15)
    scalar = harmonic_log_rates([250.0], [-80.0], 0.02, 100.0)
    np.testing.assert_allclose(scalar.quasi_quantum, expected[0, 0], rtol=2e-15)
    assert np.shape(scalar.quasi_quantum) == ()


@pytest.mark.pure
def test_one_bead_extreme_modes_reduce_to_classical_product():
    # For one bead, 2 sinh(asinh(x/2)) = x.
    for values in ([1e-200], [1e200], [1e-200, 1e200, 3.0]):
        result = log_finite_bead_partition(values, 1)
        assert result == pytest.approx(
            -math.fsum(map(math.log, values)), rel=2e-14, abs=2e-14
        )


@pytest.mark.pure
def test_finite_bead_partition_across_temperature_scales():
    quanta = np.array([[1e-16, 2.0], [3.0, 100.0]])
    expected = -math.fsum(
        math.log(2 * math.sinh(16 * math.asinh(x / 32))) for x in quanta.flat
    )
    assert log_finite_bead_partition(quanta, 16) == pytest.approx(
        expected, rel=2e-15, abs=0
    )


@pytest.mark.align
@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_aligned_rmsd_counts_atoms_instead_of_components(scale):
    from ase import Atoms

    from rgpycrumbs.geom.api.alignment import _rmsd_atoms

    ref = Atoms("HH", positions=np.zeros((2, 3)))
    other = Atoms("HH", positions=np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]]) * scale)
    assert _rmsd_atoms(ref, other) / scale == pytest.approx(
        5 / math.sqrt(2), rel=1e-15, abs=0
    )


@pytest.mark.pure
@pytest.mark.parametrize("strength", [1e-200, 1e200])
def test_endpoint_force_scale_leaves_tangential_drive_unchanged(strength):
    from rgpycrumbs.eon.lineb_alignment import action_drive

    rows = [
        {
            "positions_angstrom": [[-r, 0.0, 0.0], [r, 0.0, 0.0]],
            "gradient_eV_per_angstrom": [[0.0, strength, 0.0], [0.0, -strength, 0.0]],
            "energy_eV": r - 2.0,
        }
        for r in (1.0, 2.0, 3.0)
    ]
    drive = action_drive(
        rows, [1.0, 1.0], 0.0, 1.0, adjacent=False, spring=3.0, endpoint_kappa=4.0
    )
    for endpoint in drive["endpoints"]:
        assert endpoint["equipotential_tangent"] == pytest.approx(
            3.0 * math.sqrt(2), rel=1e-15, abs=0
        )
        assert endpoint["norm"] == pytest.approx(math.sqrt(34.0), rel=1e-15, abs=0)


@pytest.mark.align
@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_ira_rmsd_scales_residuals_before_squaring(monkeypatch, scale):
    from ase import Atoms

    from rgpycrumbs.geom import ira

    reference = Atoms("H2", positions=np.zeros((2, 3)))
    moving = Atoms("H2", positions=[[3 * scale, 0, 0], [0, 4 * scale, 0]])
    transform = ira.IRAComp(np.eye(3), np.zeros(3), np.array([1, 0]), 4 * scale)
    monkeypatch.setattr(ira, "do_ira", lambda *_args: transform)
    with np.errstate(over="raise", under="raise"):
        rmsd = ira.calculate_rmsd(reference, moving)
    assert rmsd / scale == pytest.approx(5 / math.sqrt(2), rel=2e-15, abs=0)


@pytest.mark.interpolation
def test_image_tangents_keep_both_ends_of_the_exponent_range():
    from rgpycrumbs.eon.image_force_clock import _normalize

    rows = np.array([[3e-200, 4e-200], [-4e200, 3e200]])
    with np.errstate(over="raise", under="raise"):
        unit = _normalize(rows)
    np.testing.assert_allclose(unit, [[0.6, 0.8], [-0.8, 0.6]], rtol=2e-15, atol=0)
    with pytest.raises(ValueError, match="vanishing tangent"):
        _normalize(np.vstack([rows, [0, 0]]))


@pytest.mark.interpolation
@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_orbit_diameter_weighs_whole_molecules(scale):
    from rgpycrumbs.eon.orbit_residual import orbit_extent

    positions = np.zeros((3, 2, 3))
    positions[1, 0, 0] = 3 * scale
    positions[1, 1, 1] = 2 * scale
    with np.errstate(over="raise", under="raise"):
        extent = orbit_extent(positions, [1, 4])
    assert extent["distinct_geometries"] == 2
    assert extent["max_atom_excursion_angstrom"] / scale == pytest.approx(
        3, rel=1e-15, abs=0
    )
    assert extent["mass_weighted_diameter_angstrom_sqrt_u"] / scale == pytest.approx(
        5, rel=1e-15, abs=0
    )


@pytest.mark.interpolation
@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_residual_projection_is_independent_of_force_units(scale):
    from rgpycrumbs.eon.orbit_residual import decompose_fourier_residual

    positions = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=float)
    tangent = np.roll(positions, -1, axis=0)
    forces = (3 * tangent + 4 * positions) * scale
    with np.errstate(over="raise", under="raise"):
        report = decompose_fourier_residual(positions, forces, [1, 1])
    assert report["normal_fraction_squared_inverse_mass_norm"] == pytest.approx(
        16 / 25, rel=2e-15, abs=0
    )
    for label, component in (("tangential", 3), ("normal", 4)):
        stats = report[label]
        assert stats["max_eV_per_angstrom"] / scale == pytest.approx(
            component, rel=2e-15, abs=0
        )
        assert stats["rms_eV_per_angstrom"] / scale == pytest.approx(
            component / math.sqrt(2), rel=2e-15, abs=0
        )
