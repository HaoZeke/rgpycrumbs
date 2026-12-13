# SPDX-License-Identifier: MIT
"""An optimal mirror correspondence must not invert a chiral molecular frame."""

from unittest.mock import MagicMock

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms

from rgpycrumbs.geom.api import alignment


def _volume(xyz):
    return np.linalg.det(xyz[1:] - xyz[0])


def test_mirrored_assignment_keeps_handedness_ids_and_momenta(monkeypatch):
    ref = Atoms("COFH", positions=[[0, 0, 0], [1, 0, 0], [0, 1.2, 0], [0.2, 0.3, 1.4]])
    ref.set_array("atom_id", np.array([45, 98, 12, 4]))
    ref.set_masses([12, 18, 19, 2])
    ref.set_momenta(ref.positions + [1, 2, 3])
    ref.set_constraint(FixAtoms(indices=[2]))
    mobile = ref[[2, 0, 3, 1]]
    mirror = np.diag([-1.0, 1.0, 1.0])
    mobile.positions[:] = mobile.positions @ mirror
    mobile.arrays["momenta"][:] = mobile.arrays["momenta"] @ mirror
    order = np.array([1, 3, 0, 2])
    original = mobile[order]
    ira = MagicMock()
    ira.IRA.return_value.match.return_value = (mirror, np.zeros(3), order, 0.0)
    monkeypatch.setattr(alignment, "ira_mod", ira)

    result = alignment.align_structure_robust(
        ref, mobile, alignment.IRAConfig(enabled=True)
    )
    assert result.used_ira
    np.testing.assert_array_equal(mobile.numbers, ref.numbers)
    np.testing.assert_array_equal(mobile.arrays["atom_id"], ref.arrays["atom_id"])
    np.testing.assert_array_equal(mobile.get_masses(), ref.get_masses())
    np.testing.assert_array_equal(mobile.constraints[0].get_indices(), [2])
    assert _volume(ref.positions) * _volume(mobile.positions) < 0
    np.testing.assert_allclose(
        _volume(mobile.positions), _volume(original.positions), atol=1e-12
    )
    start = original.positions - original.positions.mean(axis=0)
    end = mobile.positions - mobile.positions.mean(axis=0)
    rotation = np.linalg.lstsq(start, end, rcond=None)[0]
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        mobile.get_momenta(), original.get_momenta() @ rotation, atol=1e-12
    )
