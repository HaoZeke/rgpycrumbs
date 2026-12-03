import numpy as np
import pytest

from tests.conftest import skip_if_not_env

pytestmark = pytest.mark.instanton
skip_if_not_env("instanton")

from ase import Atoms
from scipy import constants

from rgpycrumbs.eon.molecular_instanton_rate import molecular_rate


def test_absolute_rate_uses_explicit_ring_partition_and_cancels_energy_zero():
    atoms = Atoms("H2O", positions=[[0.75, 0.5, 0], [-0.75, 0.5, 0], [0, 0, 0]])
    p, t, hbar, kb = 12, 275.0, 0.06466, constants.value("Boltzmann constant in eV/K")
    modes = [900.0, 1800.0, 3000.0]
    minimum = {"signed_wavenumbers_cm-1": modes, "electronic_energy_eV": 0.0}
    ring = np.tile(atoms.positions, (p, 1, 1))
    level = {
        "controls": {"boltzmann": kb, "hbar": hbar},
        "reference_energy": 0.0,
        "rate": {
            "temperature": t,
            "beads": p,
            "modes": 9 * p - 7,
            "log_k_times_Zr": -52.0,
        },
    }
    time_unit = 1e-10 * np.sqrt(constants.atomic_mass / constants.electron_volt)
    quantum = (
        2 * np.pi * constants.c * 100 * np.array(modes) * time_unit * hbar / (p * kb * t)
    )
    spring_terms = 4 * np.sin(np.pi * np.arange(p) / p) ** 2
    log_q = (
        -0.5 * np.log(spring_terms[:, None] + quantum**2).sum()
        - 3 * np.log(spring_terms[1:]).sum()
    )
    expected = (-52.0 - log_q - np.log(time_unit)) / np.log(10)
    actual = molecular_rate(level, minimum, atoms, ring)["log10_rate_per_s"]
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    shift = -124.5
    level["reference_energy"] = minimum["electronic_energy_eV"] = shift
    level["rate"]["log_k_times_Zr"] -= shift / (kb * t)
    ring = 2 * ring + np.array([2, 3, 4])
    actual = molecular_rate(level, minimum, atoms, ring)["log10_rate_per_s"]
    np.testing.assert_allclose(actual, expected + np.log10(8), atol=1e-11)


def test_eon_full_orbit_matches_the_equivalent_flux_record(tmp_path):
    import json

    import readcon
    from ase.io import write
    from click.testing import CliRunner

    from rgpycrumbs.eon.molecular_instanton_rate import main

    atoms = Atoms("H2O", positions=[[1, 0, 0], [0, 1, 0], [0, 0, 0]])
    equilibrium = tmp_path / "reactant.extxyz"
    write(equilibrium, atoms)
    p = 8
    controls = {"hbar": 0.06466, "boltzmann": 8.617333262e-5}
    lineb = {
        **controls,
        "molecular": True,
        "beads": p,
        "temperature": 275.0,
        "log_rate_over_reactant": -20.0,
        "spectrum": {"negative_modes": 1, "modes": 9 * p - 7},
    }
    level = {
        "controls": controls,
        "reference_energy": -1.0,
        "rate": {
            "beads": p,
            "temperature": 275.0,
            "log_k_times_Zr": -20.0,
            **lineb["spectrum"],
        },
    }
    spectrum = tmp_path / "spectrum.json"
    spectrum.write_text(
        json.dumps(
            {
                "electronic_energy_eV": -1.0,
                "signed_wavenumbers_cm-1": [900.0, 1800.0, 3000.0],
            }
        )
    )
    ring = np.tile(atoms.positions, (p, 1, 1))
    ring[:, 0, 0] += 0.125 * np.cos(2 * np.pi * np.arange(p) / p)
    rows = tmp_path / "beads.json"
    rows.write_text(json.dumps(ring.tolist()))
    records = tmp_path / "levels.jsonl"
    records.write_text(json.dumps(level))
    con = tmp_path / "lineb-orbit.con"
    frames = []
    for i, xyz in enumerate(ring):
        frames.append(
            readcon.ConFrame(
                cell=[10.0, 10.0, 10.0],
                angles=[90.0, 90.0, 90.0],
                atoms=[
                    readcon.Atom(
                        symbol=a.symbol, mass=a.mass, atom_id=j + 1, x=x, y=y, z=z
                    )
                    for j, (a, (x, y, z)) in enumerate(zip(atoms, xyz, strict=True))
                ],
                metadata={
                    "temperature_K": 275.0,
                    "tau_over_beta": i / p,
                    "lineb": lineb,
                    "lineb_orbit": {"mobile_atom_ids": [1, 2, 3]},
                },
            )
        )
    readcon.write_con(str(con), frames)
    runner = CliRunner()
    args = [str(con), str(spectrum), str(equilibrium)]
    assert runner.invoke(main, args).exit_code != 0
    measured = runner.invoke(main, [*args, "--confirm-same-energy-zero"])
    assert measured.exit_code == 0, measured.output
    expected = runner.invoke(
        main, [str(records), str(spectrum), str(equilibrium), str(rows)]
    )
    assert expected.exit_code == 0, expected.output
    data = json.loads(measured.output)
    assert data["energy_reference"]["independent_orbit_reference_energy_eV"] is None
    np.testing.assert_allclose(
        data["log10_rate_per_s"],
        json.loads(expected.output)["log10_rate_per_s"],
        atol=1e-8,
        rtol=0,
    )
    readcon.write_con(str(con), frames[::-1])
    assert "phase" in runner.invoke(main, [*args, "--confirm-same-energy-zero"]).output


def test_native_export_retains_measurements_and_scoped_counts(tmp_path):
    import json

    import pytest
    import readcon

    from rgpycrumbs.eon.molecular_instanton_rate import export_observed_ring

    atoms = Atoms(
        "OH2", positions=[[0.0, 0.0, 0.0], [0.9763, 0.0, 0.0], [0.0, 0.9763, 0.0]]
    )
    ring = np.tile(atoms.positions, (4, 1, 1))
    ring[:, 0, 0] += np.arange(4) * np.nextafter(0.00012345, 1.0)
    gradients = np.arange(ring.size, dtype=float).reshape(ring.shape) / 83.0
    counts = {"scope": "energy_level", "surface_calls": {"total": 4, "rate": 4}}
    level = {
        "level": 0,
        "evaluation_counts": counts,
        "reference_energy": -2.0,
        "controls": {"hbar": 0.06466, "boltzmann": 8.6173e-5},
        "rate": {
            "period": 2.0,
            "temperature": 323.0,
            "beads": 4,
            "negative_modes": 1,
            "modes": 29,
            "log_k_times_Zr": -1.0,
            "replica_clock": "quadrature",
            "method": "hqtst_rate_interpolated_hessian",
        },
    }
    rows = [
        {
            "request": i + 1,
            "positions_angstrom": x.ravel().tolist(),
            "energy_eV": 1.0 + i,
            "gradient_eV_per_angstrom": g.ravel().tolist(),
        }
        for i, (x, g) in enumerate(zip(ring, gradients, strict=True))
    ]
    trace, con = tmp_path / "trace.jsonl", tmp_path / "orbit.con"
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    export_observed_ring(con, level, atoms, ring, trace, 4, {"observations": trace})
    frames = list(readcon.iter_con(str(con)))
    assert np.stack([f.xyz for f in frames]).tobytes() == ring.tobytes()
    assert frames[-1].metadata["evaluation_counts"] == counts
    assert frames[-1].metadata["orbit_provenance"]["producer"] == "rgsaddle"
    assert (
        frames[-1].metadata["lineb_orbit"]["gradients_eV_per_angstrom"]
        == gradients[-1].tolist()
    )
    seed = tmp_path / "mep.json"
    seed.write_text(
        json.dumps(
            {
                "symbols": atoms.get_chemical_symbols(),
                "masses": [16.0, 2.0, 2.0],
                "reference_energy": level["reference_energy"],
            }
        )
    )
    with pytest.raises(ValueError, match="isotope masses"):
        export_observed_ring(
            con, level, atoms, ring, trace, 4, {"observations": trace}, native_seed=seed
        )
    with pytest.raises(ValueError, match="coordinates differ"):
        export_observed_ring(
            con, level, atoms, ring[::-1], trace, 4, {"observations": trace}
        )

    solver = {"package": "rginstanton", "version": "0.1.0", "revision": "abc123"}
    level["solver"] = solver
    export_observed_ring(con, level, atoms, ring, trace, 4, {"observations": trace})
    frame = next(iter(readcon.iter_con(str(con))))
    assert frame.metadata["orbit_provenance"]["producer"] == solver["package"]
    assert frame.metadata["orbit_provenance"]["solver"] == solver

    meta = tmp_path / "run_meta.json"
    meta.write_text(
        json.dumps({"reference_energy": -2.0, "solver": solver, "worker_counts": None})
    )
    export_observed_ring(
        con, level, atoms, ring, trace, 4, {"observations": trace}, run_counts=meta
    )
    frame = next(iter(readcon.iter_con(str(con))))
    assert frame.metadata["evaluation_counts"] == counts
    assert frame.metadata["orbit_provenance"]["solver"] == solver
    level["solver"] = {**solver, "revision": "def456"}
    with pytest.raises(ValueError, match="different solvers"):
        export_observed_ring(
            con, level, atoms, ring, trace, 4, {"observations": trace}, run_counts=meta
        )

    level["solver"] = solver
    # A continued level can follow previous levels in the same request ledger.
    prefix = dict(
        rows[0],
        request=0,
        measurement_source="calculator",
        rgpot_callback_requests={"computed": 99, "served": 0},
    )
    for i, row in enumerate(rows):
        row["measurement_source"] = "calculator" if i % 2 else "source_trace"
        row["rgpot_callback_requests"] = {"computed": i % 2, "served": i % 2}
    trace.write_text("".join(json.dumps(row) + "\n" for row in [prefix, *rows]))
    export_observed_ring(con, level, atoms, ring, trace, 5, {"observations": trace})
    provider = next(iter(readcon.iter_con(str(con)))).metadata["evaluation_counts"][
        "provider_level"
    ]
    assert provider == {
        "scope": "energy_level",
        "requests": 4,
        "measurement_sources": {"calculator": 2, "source_trace": 2},
        "rgpot_callback_requests": {
            "boundary": "energy_or_gradient",
            "observed_rows": 4,
            "computed": 2,
            "served": 2,
        },
    }
