# SPDX-License-Identifier: MIT
"""Same atom identities and image convention in the geometry and NEB APIs."""

import sys

import numpy as np
import pytest
from ase import Atoms

from rgpycrumbs.geom.api.alignment import (
    IRAConfig,
    align_structure_robust,
    calculate_rmsd_from_ref,
)

pytestmark = pytest.mark.align


@pytest.mark.parametrize("backend", ["installed", "ase"])
def test_periodic_centroid_survives_lattice_crossing(monkeypatch, backend):
    if backend == "ase":
        monkeypatch.setitem(sys.modules, "readcon_ops", None)
    reference = Atoms("H5", positions=np.zeros((5, 3)), cell=[10] * 3, pbc=True)
    mobile = reference.copy()
    mobile.positions[:, 0] = [4.99, -4.99, 15.01, -4.99, -4.99]
    r = calculate_rmsd_from_ref([mobile], None, reference, 1.8)
    np.testing.assert_allclose(r, [3.992], rtol=0, atol=1e-12)
    align_structure_robust(reference, mobile, IRAConfig(enabled=False))
    np.testing.assert_allclose(mobile.positions.sum(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(
        mobile.positions[:, 0], [7.984] + [-1.996] * 4, rtol=0, atol=1e-12
    )
