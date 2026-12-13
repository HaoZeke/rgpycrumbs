# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""plt-neb on gpridge output: band.con (readcon), observation archives and
older band.h5 files, all written in the test."""

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
h5py = pytest.importorskip("h5py")
pytest.importorskip("polars")
pytest.importorskip("ase")
pytest.importorskip("readcon")

import matplotlib.pyplot as plt
import numpy as np
from click.testing import CliRunner

from tests._optional_imports import has_module_spec, optional_import_available

if not optional_import_available("chemparseplot.parse.trajectory.band_h5"):
    pytest.skip("chemparseplot without the gpridge band reader", allow_module_level=True)

from chemparseplot.parse.trajectory.band_h5 import (
    read_band,
    read_observations,
    write_band_con,
    write_observation_archive,
)

from rgpycrumbs.eon.plt_neb import main

N_IMAGES = 6
N_ATOMS = 3
N_ROWS = 9
Z = [1, 8, 1]


def _write_old_band(path):
    """A band.h5 as older gpridge runs wrote it."""
    rng = np.random.default_rng(5)
    base = np.array([[10.0, 10.0, 10.0], [10.96, 10.0, 10.0], [11.2, 10.9, 10.0]])
    t = np.linspace(0.0, 1.0, N_IMAGES)
    shift = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-2.0, 0.4, 0.3]])
    positions = base[None] + t[:, None, None] * shift[None]
    energies = -10.0 + 0.6 * np.sin(np.pi * t)
    gradients = 0.05 * rng.standard_normal((N_IMAGES, N_ATOMS, 3))
    rows = positions[rng.integers(0, N_IMAGES, N_ROWS)] + 0.05 * rng.standard_normal(
        (N_ROWS, N_ATOMS, 3)
    )
    with h5py.File(path, "w") as f:
        f["training/n_rows"] = np.array([float(N_ROWS)])
        f["training/dof"] = np.array([float(3 * N_ATOMS)])
        f["training/positions"] = rows.reshape(-1)
        f["training/gradients"] = 0.1 * rng.standard_normal(rows.size)
        f["training/energies"] = -10.0 + 0.5 * rng.random(N_ROWS)
        for i in range(N_IMAGES):
            f[f"converged/{i}/positions"] = positions[i].reshape(-1)
            f[f"converged/{i}/gradient"] = gradients[i].reshape(-1)
            f[f"converged/{i}/energy"] = np.array([energies[i]])
        f["summary/barrier_eV"] = np.array([energies.max() - energies[0]])
        f["summary/max_energy_image"] = np.array([float(np.argmax(energies))])
    return path


def _readcon_run(tmp_path):
    """band.con and obs-archive, as a current gpridge run writes them."""
    h5 = _write_old_band(tmp_path / "old.h5")
    band = read_band(h5, atomic_numbers=Z, cell=[30.0, 30.0, 30.0])
    con = write_band_con(band, tmp_path / "band.con")
    archive = None
    try:
        obs = read_observations(h5, atomic_numbers=Z, cell=[30.0, 30.0, 30.0])
        archive = tmp_path / "obs-archive"
        write_observation_archive(obs, archive)
    except (ImportError, AttributeError):
        archive = None
    return h5, con, archive


def _plt(args):
    result = CliRunner().invoke(main, [*args, "--plot-structures", "none", "--dpi", "72"])
    plt.close("all")
    return result


def test_help_names_the_gpridge_inputs():
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "--augment-observations" in result.output
    assert "band.con" in result.output


def test_profile_from_band_con(tmp_path):
    _, con, _ = _readcon_run(tmp_path)
    out = tmp_path / "profile.png"
    result = _plt(["--source", "traj", "--input-traj", str(con), "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert out.exists()


def test_profile_from_an_older_band_h5(tmp_path):
    h5 = _write_old_band(tmp_path / "band.h5")
    out = tmp_path / "profile.png"
    result = _plt(["--source", "hdf5", "--input-h5", str(h5), "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert out.exists()


@pytest.mark.skipif(not has_module_spec("ira_mod"), reason="landscape RMSD needs IRA")
def test_landscape_from_band_con_with_archive_observations(tmp_path):
    _, con, archive = _readcon_run(tmp_path)
    if archive is None:
        pytest.skip("readcon-db without the Python archive writer")
    out = tmp_path / "landscape.png"
    result = _plt(
        [
            "--source",
            "traj",
            "--input-traj",
            str(con),
            "--plot-type",
            "landscape",
            "--landscape-mode",
            "path",
            "--augment-observations",
            str(archive),
            "-o",
            str(out),
        ]
    )
    assert result.exit_code == 0, result.output
    assert "Added" in result.output or out.exists()
    assert out.exists()


def test_trace_step_reads_matching_hdf5_path(tmp_path):
    h5 = _write_old_band(tmp_path / "band.h5")
    band = read_band(h5)
    with h5py.File(h5, "a") as f:
        step = f.create_group("trace/0007")
        step["energies"] = band.energies + 0.1
        g = step.create_group("global_gp")
        g["n_images"] = N_IMAGES
        g["dof"] = 3 * N_ATOMS
        g["positions"] = band.positions.ravel()
        g["gradients"] = band.gradients.ravel()
    out = tmp_path / "iteration.svg"
    args = ["--source", "hdf5", "--input-h5", str(h5), "-o", str(out), "--trace-step"]
    selected = _plt([*args, "7"])
    assert selected.exit_code == 0, selected.output
    assert "<svg" in out.read_text()
    missing = _plt([*args, "8"])
    assert missing.exit_code != 0
    assert "Available steps are 7" in missing.output
    wrong_source = _plt(["--trace-step", "7"])
    assert wrong_source.exit_code != 0
    assert "--source hdf5" in wrong_source.output


def test_normalized_force_is_conjugate_to_normalized_arc_length():
    from rgpycrumbs.eon.plt_neb import _normalize_path

    data = np.zeros((5, 3))
    data[1] = [0, 2, 4]
    data[3] = [0, -0.5, 0]
    _normalize_path(data)
    np.testing.assert_array_equal(data[1], [0, 0.5, 1])
    np.testing.assert_array_equal(data[3], [0, -2, 0])


def test_relative_profile_is_measured_from_the_reactant(tmp_path, monkeypatch):
    from rgpycrumbs.eon import plt_neb

    h5 = _write_old_band(tmp_path / "band.h5")
    seen = {}

    def record(ax, x, y, *args, **kwargs):
        seen["ax"] = ax
        seen["energy"] = y.copy()
        ax.plot(x, y)

    monkeypatch.setattr(plt_neb, "plot_energy_path", record)
    args = ["--source", "hdf5", "--input-h5", str(h5), "--normalize-rc"]
    result = CliRunner().invoke(plt_neb.main, [*args, "-o", str(tmp_path / "p.png")])
    assert result.exit_code == 0, result.output
    assert seen["ax"].get_xlabel() == "Normalized path length"
    assert seen["ax"].get_legend() is None
    np.testing.assert_allclose(seen["energy"], read_band(h5).energies + 10)
    plt.close("all")
