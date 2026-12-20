# SPDX-License-Identifier: MIT
"""Map exports honour the same display palette as an individual profile."""

import numpy as np
import pytest


@pytest.mark.surfaces
@pytest.mark.parametrize("mode", ["atlas", "relief"])
def test_dark_map_background_and_figure_cleanup(tmp_path, mode):
    import matplotlib.pyplot as plt
    import polars as pl
    from ase import Atoms
    from matplotlib.colors import to_hex

    from rgpycrumbs.eon.neb_records import draw_map

    atoms = [
        Atoms("COH", positions=[[0, 0, 0], [1.2, 0, 0], [x, 1, 0]])
        for x in (0, 0.6, 1.2)
    ]
    table = pl.DataFrame(
        {
            "step": [0, 0, 0],
            "r": [0.0, 0.4, 0.6],
            "p": [0.6, 0.5, 0.0],
            "z": [2.0, 2.67, 1.93],
            "grad_r": [0.0, 0.0, 0.0],
            "grad_p": [0.0, 0.0, 0.0],
        }
    )
    dest = tmp_path / f"{mode}.png"
    before = plt.get_fignums()
    settings = {
        "energy_unit": "eV",
        "title": "Exchange",
        "landscape_mode": mode,
        "landscape_path": "last",
        "project_path": False,
        "surface_type": "imq",
        "rbf_smoothing": 0.25,
        "output_file": dest,
        "theme": "ruhi-dark",
        "dpi": 80,
    }
    fit = {"optimize": False, "smoothing": 0.01}
    assert draw_map(table, atoms, [], settings, fit) == dest
    assert plt.get_fignums() == before
    assert to_hex(plt.imread(dest)[0, 0]) == "#101e2a"
    assert np.array_equal(table["z"].to_numpy(), [2, 2.67, 1.93])
