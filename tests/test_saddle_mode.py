"""Rigid projection and isotope weighting of a diatomic saddle."""

import numpy as np
import pytest

pytestmark = pytest.mark.align


def test_isotope_stretch_excludes_five_rigid_modes():
    from ase import Atoms
    from scipy.constants import atomic_mass, c, electron_volt

    from rgpycrumbs.geom.saddle_mode import internal_modes

    atoms = Atoms("HH", positions=[[0, 0, 0], [1, 0, 0]], masses=[1, 2])
    hessian = np.zeros((6, 6))
    hessian[np.ix_([0, 3], [0, 3])] = [[-1, 1], [1, -1]]
    frequencies, modes = internal_modes(atoms, hessian)
    # A force constant of 1 eV per square angstrom and the reduced mass 2/3 u.
    omega = np.sqrt(1.5 * electron_volt * 1e20 / atomic_mass)
    expected = -omega / (2 * np.pi * 100 * c)
    np.testing.assert_allclose(frequencies, [expected], rtol=1e-12)
    mode = modes[0]
    np.testing.assert_allclose(mode[0], -2 * mode[1], atol=1e-15)
    np.testing.assert_allclose(np.sum(atoms.get_masses()[:, None] * mode**2), 1.0)
