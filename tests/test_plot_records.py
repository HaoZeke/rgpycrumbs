# SPDX-License-Identifier: MIT
"""Path selection, stamped records and logging in a shared plotting process."""

import logging
from pathlib import Path

import numpy as np
import pytest
import readcon

from rgpycrumbs.eon.neb_records import native_steps, paired_paths
from rgpycrumbs.eon.plot_config import run_plot


@pytest.mark.eon
def test_band_selection_joins_energies_and_geometry_by_stamp():
    # The moving atom changes row in the highest image. The end arrives first.
    frames = []
    for bead in (2, 0, 1):
        atoms = [
            readcon.Atom("H", 1.0, 0.0, 0.0, atom_id=23),
            readcon.Atom("H", 2 + bead / 4, 0.0, 0.0, atom_id=5),
        ]
        if bead == 1:
            atoms.reverse()
        metadata = {
            "neb_band": 31,
            "neb_bead": bead,
            "energy": (-3.0, -2.5, -3.25)[bead],
            "reaction_coordinate": bead / 4,
            "pbc": [False] * 3,
        }
        frames.append(readcon.ConFrame([12] * 3, [90] * 3, atoms, metadata=metadata))
    settings = {"source": "eon", "frames": frames, "trajectory_id": ()}
    (step,) = native_steps(settings)
    assert step.band == 31
    np.testing.assert_array_equal(step.distance, [0.0, 0.25, 0.5])
    np.testing.assert_array_equal(step.relative, [0.0, 0.5, -0.25])
    peak = step.atoms[np.argmax(step.energy)]
    np.testing.assert_array_equal(peak.arrays["atom_id"], [5, 23])
    np.testing.assert_array_equal(peak.positions[:, 0], [2.25, 1.0])
    with pytest.raises(ValueError, match="readcon-db"):
        native_steps({**settings, "trajectory_id": 0})


@pytest.mark.pure
def test_explicit_corpus_rejects_a_second_geometry_source():
    for other in (
        {"con_file": "neb.con"},
        {"input_traj": "path.traj"},
        {"source": "hdf5"},
    ):
        with pytest.raises(ValueError, match="--corpus on its own"):
            native_steps({"source": "eon", "corpus": "run/readcon.db", **other})


@pytest.mark.pure
def test_legacy_pairs_use_numeric_step_ids_and_reject_duplicates():
    tables = [Path("neb_10.dat"), Path("neb_002.dat")]
    paths = [Path("neb_path_2.con"), Path("neb_path_010.con")]
    assert paired_paths(tables, paths) == (tables[::-1], paths)
    with pytest.raises(ValueError, match="Duplicate legacy step 2"):
        paired_paths([*tables, Path("neb_2.dat")], paths)
    with pytest.raises(ValueError, match="Unpaired"):
        paired_paths(tables, paths[:1])
    with pytest.raises(ValueError, match="numeric step suffix"):
        paired_paths(tables, [*paths, Path("neb.con")])


@pytest.mark.pure
@pytest.mark.parametrize("command", ["min", "saddle"])
def test_verbose_logging_ends_with_the_plot(command, monkeypatch):
    monkeypatch.setenv("RGPYCRUMBS_AUTO_DEPS", "0")
    root = logging.getLogger()
    initial = root.level

    def render(settings):
        assert settings["verbose"]
        return root.level

    def broken(settings):
        assert render(settings) == logging.DEBUG
        raise ValueError("invalid input")

    try:
        root.setLevel(logging.WARNING)
        assert run_plot(command, render, verbose=True) == logging.DEBUG
        assert root.level == logging.WARNING
        with pytest.raises(ValueError, match="invalid input"):
            run_plot(command, broken, verbose=True)
        assert root.level == logging.WARNING
    finally:
        root.setLevel(initial)
