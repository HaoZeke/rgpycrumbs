"""The audit command on the harmonic orbit of a parabolic barrier.

On V(x) = V0 - M w^2 x^2 / 2 with w = 2 pi / beta, every amplitude A gives the
stationary orbit x = A cos(w tau). Its kinetic action is beta M w^2 A^2 / 4 and
its total action beta (V0 - reference), in units of hbar.
"""

import json

import numpy as np
import pytest

readcon = pytest.importorskip("readcon")
spectral = pytest.importorskip("chemparseplot.parse.spectral_instanton")

from chemparseplot.units import Q_  # noqa: E402
from click.testing import CliRunner  # noqa: E402

from rgpycrumbs._constants import BOLTZMANN, HARTREE  # noqa: E402
from rgpycrumbs.instanton.audit_orbit import main  # noqa: E402

needs_orbit_files = pytest.mark.skipif(
    not hasattr(spectral, "read_orbit"),
    reason="orbit files need a chemparseplot release after 1.19",
)

U = 2.0**-53
TEMPERATURE = 210.0
BETA = HARTREE / (BOLTZMANN * TEMPERATURE)
NODES, COSINES = 17, 8
AMU = 1822.8885  # the default of --amu-to-electron-mass
MASS = 1.00784 * AMU
OMEGA = 2 * np.pi / BETA
AMPLITUDE = 0.6  # bohr
BARRIER = 0.02  # hartree above the reference
REFERENCE_EV = -1243.107


@pytest.fixture
def batch(tmp_path):
    directory = tmp_path / "batch-00001"
    directory.mkdir()
    x = AMPLITUDE * np.cos(np.pi * np.arange(NODES) / (NODES - 1))
    energy = BARRIER - 0.5 * MASS * OMEGA**2 * x**2
    energy = REFERENCE_EV + Q_(energy, "hartree").to("eV").magnitude
    force = Q_(MASS * OMEGA**2 * x, "hartree / bohr").to("eV / angstrom").magnitude
    x = Q_(x, "bohr").to("angstrom").magnitude
    for i in range(NODES):
        atoms = [
            readcon.Atom("H", 5 + float(x[i]), 5.0, 5.0, atom_id=3, mass=1.00784),
            readcon.Atom("O", 4.0, 5.0, 5.0, fixed=[True] * 3, atom_id=1, mass=15.999),
            readcon.Atom("O", 6.5, 5.0, 5.0, fixed=[True] * 3, atom_id=2, mass=15.999),
        ]
        frame = readcon.ConFrame([10.0] * 3, [90.0] * 3, atoms)
        readcon.write_con(str(directory / f"geom-{i}.con"), [frame])
        rows = [[float(force[i]), 0.0, 0.0], [0.0] * 3, [0.0] * 3]
        text = "\n".join(" ".join(map(repr, row)) for row in rows)
        (directory / f"result-{i}.txt").write_text(f"{float(energy[i])!r}\n{text}\n")
    return directory


def settings(**changes):
    values = {"beta": BETA, "cosines": COSINES, "reference-ev": REFERENCE_EV} | changes
    return [f"--{k}={v!r}" for k, v in values.items() if v is not None]


def run(*args):
    result = CliRunner().invoke(main, [str(arg) for arg in args])
    if result.exit_code:
        return result
    return json.loads(result.stdout)


def check_physics(report):
    kinetic = BETA * MASS * OMEGA**2 * AMPLITUDE**2 / 4
    # Energies near -1243 eV carry an absolute rounding error of 1243 U eV,
    # and each term of the action is multiplied by beta.
    zero = BETA * 1243.2 / 27.2 * 8 * U
    assert report["kinetic_action_over_hbar"] == pytest.approx(kinetic, rel=1e-13)
    assert report["action_over_hbar"] == pytest.approx(BETA * BARRIER, abs=2 * zero)
    assert report["max_potential_rise_ev"] == pytest.approx(
        Q_(BARRIER, "hartree").to("eV").magnitude, abs=1243.2 * 8 * U
    )
    # Two terms of this size cancel in the residual. The proton sits at 5
    # angstrom, so a stored displacement is rounded relative to 5, not to A.
    scale = OMEGA**2 * BETA / 2 * np.sqrt(MASS) * (AMPLITUDE + 10)
    assert report["max_mass_weighted_residual"] <= 100 * U * scale
    assert report["reconstruction_error_bohr"] < 1e-13
    assert report["beta_hartree_inverse"] == pytest.approx(BETA, rel=1e-15)
    assert (report["orbit_nodes"], report["cosines"]) == (NODES, COSINES)
    assert report["reference_ev"] == REFERENCE_EV


def test_a_batch_of_a_parabolic_barrier_has_its_closed_form_action(batch, tmp_path):
    plot = tmp_path / "orbit.pdf"
    report = run(batch, *settings(), "--transfer-ids", 3, 1, 2, "--plot", plot)
    check_physics(report)
    amplitude = Q_(AMPLITUDE, "bohr").to("angstrom").magnitude
    # Donor at x = 4 and acceptor at x = 6.5, proton at 5 +- A: the difference
    # of the two distances is (6.5 - x) - (x - 4) = 0.5 -+ 2A.
    assert report["receiver_minus_donor_distance_range_angstrom"] == pytest.approx(
        [0.5 - 2 * amplitude, 0.5 + 2 * amplitude]
    )
    assert report["proton_arc_angstrom"] == pytest.approx(2 * amplitude)
    assert plot.stat().st_size > 1000


@pytest.mark.parametrize("name", ["beta", "cosines", "reference-ev"])
def test_a_batch_needs_the_settings_that_its_files_do_not_hold(batch, name):
    result = run(batch, *settings(**{name: None}))
    assert result.exit_code == 2
    assert f"--{name}" in result.output


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"cosines": 9}, "2 * cosines + 1 nodes"),
        ({"beta": -1.0}, "positive masses and beta"),
    ],
)
def test_unusable_settings_end_with_a_message(batch, changes, message):
    result = run(batch, *settings(**changes))
    assert result.exit_code == 1
    assert message in result.output


def test_transfer_atoms_must_be_in_the_batch(batch):
    result = run(batch, *settings(), "--transfer-ids", 3, 1, 9)
    assert result.exit_code == 1
    assert "atom 9" in result.output


@pytest.fixture
def record(batch):
    return spectral.OrbitRecord(
        spectral.read_oracle_batch(batch),
        node=np.arange(NODES),
        phase=np.linspace(0, 0.5, NODES),
        temperature=Q_(TEMPERATURE, "kelvin"),
        reference=Q_(REFERENCE_EV, "eV"),
        nodes=NODES,
        cosines=COSINES,
        converged=True,
        residual=spectral.OrbitResidual(1e-9, "largest component", "hartree**0.5"),
        fluctuation_nodes=64,
        producer="test 1.0",
    )


@needs_orbit_files
def test_an_orbit_file_supplies_its_own_settings(record, tmp_path):
    path = spectral.write_orbit(tmp_path / "orbit.con", record)
    report = run(path, "--transfer-ids", 3, 1, 2, "--plot", tmp_path / "orbit.pdf")
    check_physics(report)
    assert report["status"] == "converged"
    assert report["temperature_K"] == TEMPERATURE
    assert report["fluctuation_nodes"] == 64
    assert report["producer"] == "test 1.0"
    assert report["reported_residual"] == {
        "value": 1e-9,
        "norm": "largest component",
        "unit": "hartree**0.5",
    }


@needs_orbit_files
def test_an_orbit_file_refuses_a_second_set_of_settings(record, tmp_path):
    path = spectral.write_orbit(tmp_path / "orbit.con", record)
    result = run(path, "--beta", 1000.0)
    assert result.exit_code == 2
    assert "--beta" in result.output


@needs_orbit_files
def test_a_trial_with_missing_nodes_is_refused_by_name(record, tmp_path):
    import dataclasses

    keep = np.delete(np.arange(NODES), [3, 4])
    data = record.batch
    trial = dataclasses.replace(
        record,
        batch=dataclasses.replace(
            data,
            positions=data.positions[keep],
            energy=data.energy[keep],
            forces=data.forces[keep],
        ),
        node=keep,
        phase=record.phase[keep],
        converged=False,
    )
    result = run(spectral.write_orbit(tmp_path / "trial.con", trial))
    assert result.exit_code == 1
    assert "[3, 4]" in result.output


@needs_orbit_files
def test_an_unevenly_spaced_orbit_is_refused(record, tmp_path):
    import dataclasses

    uneven = 0.25 * (1 - np.cos(np.linspace(0, np.pi, NODES)))
    uneven[-1] = 0.5
    path = spectral.write_orbit(
        tmp_path / "chirped.con", dataclasses.replace(record, phase=uneven)
    )
    result = run(path)
    assert result.exit_code == 1
    assert "evenly spaced" in result.output


def test_an_older_plotter_is_named_when_a_file_needs_a_newer_one(tmp_path, monkeypatch):
    path = tmp_path / "orbit.con"
    path.write_text("")
    monkeypatch.delattr(spectral, "read_orbit", raising=False)
    result = run(path)
    assert result.exit_code == 1
    assert "newer chemparseplot" in result.output
