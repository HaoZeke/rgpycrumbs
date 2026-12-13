# SPDX-License-Identifier: MIT
"""Cold and cached LI-NEB runs must agree on every physical observation."""

import hashlib
import json

import pytest
import readcon
from click.testing import CliRunner

from rgpycrumbs.eon.lineb_replay import compare, main

pytestmark = pytest.mark.instanton


def _write_run(directory, computed, *, offset=0.0, warm=False):
    directory.mkdir()
    mode = "read" if warm else "write"
    (directory / "config.ini").write_text(
        f"[Lineb]\ninitial_path = seed.con\nresult_cache = {mode}\nimages = 3\n"
    )
    counts = {
        "surface_calls": {"total": 3},
        "potential_calls": {"total": 3},
        "rgpot_results": {"computed": computed, "hits": 3 - computed},
    }
    source = directory / "source-level.jsonl"
    source.write_text(json.dumps({"calls": 3, "evaluation_counts": {"total": 3}}) + "\n")
    native = {
        "evaluation_counts": counts,
        "physical_launches": computed,
        "scf_convergence_reports": computed,
        "source": {"level": hashlib.sha256(source.read_bytes()).hexdigest()},
        "source_level": 2,
        "source_level_counts": {"total": 3},
        "reference_energy_eV": -4.25,
        "saddle_energy_eV": -4.0,
    }
    (directory / "native.json").write_text(json.dumps(native))
    (directory / "absolute_rate.json").write_text(json.dumps({"log10_rate_per_s": 1.25}))
    frames = []
    observed = []
    for i in range(3):
        atoms = [
            readcon.Atom("H", 1.0, 0.0, 0.0, mass=1.0, atom_id=7),
            readcon.Atom("H", 2.0 + i / 8, 0.0, 0.0, mass=1.0, atom_id=11),
        ]
        meta = {"evaluation_counts": counts, "energy": -4.25 + i / 8}
        frames.append(readcon.ConFrame([12] * 3, [90] * 3, atoms, metadata=meta))
        gradients = [[1.0, 0.0, 0.0], [-1.0, 0.0, offset if i == 1 else 0.0]]
        orbit = {"mobile_atom_ids": [7, 11], "gradients_eV_per_angstrom": gradients}
        observed.append(
            readcon.ConFrame(
                [12] * 3, [90] * 3, atoms, metadata={**meta, "lineb_orbit": orbit}
            )
        )
    readcon.write_con(str(directory / "lineb.con"), frames)
    readcon.write_con(str(directory / "lineb-orbit.con"), observed)
    seed = readcon.ConFrame([12] * 3, [90] * 3, list(frames[0].atoms))
    readcon.write_con(str(directory / "seed.con"), [seed])


def test_replay_preserves_the_band_and_removes_physical_launches(tmp_path):
    cold, warm = tmp_path / "cold", tmp_path / "warm"
    _write_run(cold, 3)
    _write_run(warm, 0, warm=True)
    spectrum = tmp_path / "spectrum.dat"
    spectrum.write_text("0.5 0.75 1.25\n")
    result = CliRunner().invoke(
        main, [str(cold), str(warm), "--require-absolute", "--rate-input", str(spectrum)]
    )
    assert result.exit_code == 0, result.exception or result.output
    report = json.loads(result.output)
    assert report["identical_physics"] is True
    assert report["counts"]["cold"]["physical_launches"] == 3
    assert report["counts"]["warm"]["physical_launches"] == 0
    assert report["differences"]["absolute_rate.log10_rate_per_s"]["max_abs"] == 0
    assert report["input_sha256"]["rate_inputs"] == [
        {
            "file": spectrum.name,
            "sha256": hashlib.sha256(spectrum.read_bytes()).hexdigest(),
        }
    ]
    assert report["source_level_counts"] == {
        "band_calls": 3,
        "evaluation_counts": {"total": 3},
    }
    for trajectory in ("lineb.con", "lineb-orbit.con"):
        info = report["trajectories"][trajectory]
        assert info["frames"] == 3
        assert [atom["id"] for atom in info["atoms"]] == [7, 11]


def test_replay_localizes_a_single_changed_force_component(tmp_path):
    cold, warm = tmp_path / "cold", tmp_path / "warm"
    _write_run(cold, 3)
    _write_run(warm, 0, warm=True, offset=0.125)
    report = compare(cold, warm, require_absolute=True)
    assert report["identical_physics"] is False
    field = "lineb-orbit.con.metadata.lineb_orbit.gradients_eV_per_angstrom"
    assert report["differences"][field] == {
        "shape": [2, 3],
        "max_abs": 0.125,
        "index": [1, 2],
        "frame": 1,
    }
    result = CliRunner().invoke(main, [str(cold), str(warm), "--require-absolute"])
    assert result.exit_code == 1
    assert "physical outputs differ" in result.output


def test_identical_gradients_do_not_excuse_a_warm_launch(tmp_path):
    cold, warm = tmp_path / "cold", tmp_path / "warm"
    _write_run(cold, 3)
    _write_run(warm, 1, warm=True)
    with pytest.raises(ValueError, match="warm replay launched physical evaluations"):
        compare(cold, warm, require_absolute=True)
