# SPDX-License-Identifier: MIT
"""Requirements for an independent structure overlaid on a stamped band."""

from types import SimpleNamespace

import numpy as np
import pytest


def test_identical_atoms_keep_their_ids_in_reference():
    from ase import Atoms

    from rgpycrumbs.eon.neb_records import _match_reference

    frame = Atoms("HHO", positions=[[-1, 0, 0], [1, 0, 0], [0, 0.5, 0]])
    frame.set_array("atom_id", np.array([4, 17, 81]))
    step = SimpleNamespace(energy=[1], atoms=[frame])
    overlay = frame[[1, 2, 0]]
    ordered = _match_reference(overlay, step, 1.8)
    np.testing.assert_array_equal(ordered.positions, frame.positions)
    np.testing.assert_array_equal(ordered.arrays["atom_id"], [4, 17, 81])
    np.testing.assert_array_equal(overlay.arrays["atom_id"], [17, 81, 4])


@pytest.mark.parametrize(
    ("ids", "message"),
    [
        ([17, 17, 4], "Duplicate"),
        ([17, 81, 82], "IDs or species differ"),
        ([81, 17, 4], "IDs or species differ"),
        ([17.2, 81.0, 4.0], "must be integers"),
    ],
)
def test_inconsistent_reference_is_not_silently_relabelled(ids, message):
    from ase import Atoms

    from rgpycrumbs.eon.neb_records import _match_reference

    frame = Atoms("HHO")
    frame.set_array("atom_id", np.array([4, 17, 81]))
    overlay = Atoms("HOH")
    overlay.set_array("atom_id", np.array(ids))
    step = SimpleNamespace(energy=[1], atoms=[frame])
    with pytest.raises(ValueError, match=message):
        _match_reference(overlay, step, 1.8)


@pytest.mark.parametrize("selection", [0, (0,), 14])
def test_trajectory_needs_a_corpus(selection):
    from rgpycrumbs.eon.neb_records import native_steps

    with pytest.raises(ValueError, match="needs a readcon-db corpus"):
        native_steps({"source": "hdf5", "trajectory_id": selection})
