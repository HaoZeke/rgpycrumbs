"""Rigid projection and isotope weighting of a diatomic saddle."""

import numpy as np
import pytest

pytestmark = pytest.mark.align


def test_isotope_stretch_excludes_five_rigid_modes():
    from ase import Atoms
    from ase.units import _amu, _e, _hbar, invcm

    from rgpycrumbs.geom.saddle_mode import internal_modes

    atoms = Atoms("HH", positions=[[0, 0, 0], [1, 0, 0]], masses=[1, 2])
    hessian = np.zeros((6, 6))
    hessian[np.ix_([0, 3], [0, 3])] = [[-1, 1], [1, -1]]
    frequencies, modes = internal_modes(atoms, hessian)
    expected = -(1.5**0.5) * _hbar * 1e10 / (np.sqrt(_amu * _e) * invcm)
    np.testing.assert_allclose(frequencies, [expected], rtol=1e-12)
    mode = modes[0]
    np.testing.assert_allclose(mode[0], -2 * mode[1], atol=1e-15)
    np.testing.assert_allclose(np.sum(atoms.get_masses()[:, None] * mode**2), 1.0)
