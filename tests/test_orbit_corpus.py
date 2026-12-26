"""The orbit-corpus command lists the orbits of a corpus of spectral-instanton."""

import json

import numpy as np
import pytest

spectral = pytest.importorskip("chemparseplot.parse.spectral_instanton")
if not hasattr(spectral, "read_orbit_corpus"):
    pytest.skip("this chemparseplot reads no corpus of orbits", allow_module_level=True)
pytest.importorskip("readcon")
pytest.importorskip("readcon_db")

from chemparseplot.parse.con.io import read_con_frames
from chemparseplot.parse.eon.con_io import write_corpus_trajectory
from chemparseplot.units import Q_
from click.testing import CliRunner

from rgpycrumbs.instanton.orbit_corpus import main
from tests._spectral_rate import ROW, document

pytestmark = pytest.mark.instanton

NODES = 17


def _orbit(kelvin, depth):
    """Four atoms at rest whose energy lies ``depth`` eV lower at a quarter period."""
    phase = np.linspace(0, 0.5, NODES)
    positions = np.zeros((NODES, 4, 3))
    positions[:, :, 2] = [1.5, 0.0, 0.9, 2.8]
    batch = spectral.OracleBatch(
        positions=Q_(positions, "angstrom"),
        energy=Q_(1.0 - depth * np.sin(2 * np.pi * phase), "eV"),
        forces=Q_(np.zeros_like(positions), "eV/angstrom"),
        masses=Q_([1.0, 12.0, 1.0, 12.0], "amu"),
        mobile=np.ones(4, dtype=bool),
        cell=Q_([10.0, 10.0, 10.0], "angstrom"),
        angles=Q_([90.0, 90.0, 90.0], "degree"),
        atom_ids=(7, 3, 4, 9),
        symbols=("H", "C", "H", "C"),
    )
    return spectral.OrbitRecord(
        batch,
        node=np.arange(NODES),
        phase=phase,
        temperature=Q_(kelvin, "kelvin"),
        reference=Q_(1.0, "eV"),
        nodes=NODES,
        cosines=3,
        converged=True,
        residual=spectral.OrbitResidual(2.5e-7, "maximum", "hartree**0.5"),
    )


@pytest.fixture
def corpus(tmp_path):
    """Orbits at 200 K and 150 K as trajectories 1 and 2; the first has a report."""
    path = tmp_path / "orbits.db"
    cases = ((1, 200.0, 0.1, True), (2, 150.0, 0.3, False))
    for trajectory, kelvin, depth, reported in cases:
        file = tmp_path / f"orbit-{trajectory}.con"
        spectral.write_orbit(file, _orbit(kelvin, depth))
        report = document(ROW | {"temperature_k": kelvin})
        write_corpus_trajectory(
            path,
            trajectory,
            read_con_frames(file),
            source="spectral-instanton 0.16.0 scan",
            metadata={spectral.REPORT_KEY: report} if reported else None,
        )
    return path


def test_every_orbit_has_its_grid_and_the_rate_stored_beside_it(corpus):
    result = CliRunner().invoke(main, [str(corpus)])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    assert summary["corpus"] == str(corpus)
    first, second = summary["orbits"]
    assert (first["trajectory"], second["trajectory"]) == (1, 2)
    assert (first["temperature_K"], second["temperature_K"]) == (200.0, 150.0)
    assert first["source"] == "spectral-instanton 0.16.0 scan"
    assert (first["nodes"], first["missing_nodes"], first["cosines"]) == (NODES, 0, 3)
    assert first["converged"] is True
    assert first["residual"] == 2.5e-7
    assert (first["status"], first["ln_kappa"]) == ("ok", ROW["ln_kappa"])
    assert first["bar"] == ROW["stopping_bar"]["total"]
    assert first["git_sha"] == "<commit>"
    assert (second["status"], second["ln_kappa"], second["bar"]) == (None, None, None)


def test_named_trajectories_are_kept_and_an_absent_one_is_refused(corpus):
    result = CliRunner().invoke(main, [str(corpus), "--trajectory", "2"])
    assert result.exit_code == 0, result.output
    (kept,) = json.loads(result.output)["orbits"]
    assert kept["trajectory"] == 2
    arguments = [str(corpus), "--trajectory", "2", "--trajectory", "7"]
    result = CliRunner().invoke(main, arguments)
    assert result.exit_code == 1
    assert "no orbit in trajectory 7" in result.output


def test_the_figure_of_a_corpus_is_written(corpus, tmp_path):
    pytest.importorskip("matplotlib")
    figure = tmp_path / "orbits.pdf"
    result = CliRunner().invoke(main, [str(corpus), "--plot", str(figure)])
    assert result.exit_code == 0, result.output
    assert figure.read_bytes().startswith(b"%PDF")
