# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rgoswami@ieee.org>
# SPDX-License-Identifier: MIT
"""Regression tests for CLI, lock, path, and non-finite input defects."""

from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np
import pytest
from click.testing import CliRunner

from rgpycrumbs.interpolation import spline_interp
from rgpycrumbs.kinetics import log_finite_bead_partition
from rgpycrumbs.locks import (
    PINS_ENV,
    apply_pin_to_spec,
    pins_from_env,
    pins_to_constraint_lines,
    pypi_pins_from_cyclonedx,
)


def test_constraint_lines_reject_option_injection():
    assert pins_to_constraint_lines({"jax": "0.4.31", "numpy": "2.0.2"}) == [
        "jax==0.4.31",
        "numpy==2.0.2",
    ]
    assert apply_pin_to_spec("numpy>=1", {"numpy": "1.0.0+cpu"}) == "numpy==1.0.0+cpu"
    with pytest.raises(ValueError):
        pins_to_constraint_lines({"--extra-index-url": "http://127.0.0.1:9/simple"})
    with pytest.raises(ValueError):
        pins_to_constraint_lines(
            {"numpy": "1.0\u2028--extra-index-url http://127.0.0.1:9/simple"}
        )
    with pytest.raises(ValueError):
        pins_to_constraint_lines(
            {"numpy": "1.0\v--extra-index-url http://127.0.0.1:9/simple"}
        )


def test_cyclonedx_and_env_pins_reject_option_injection():
    evil = {
        "bomFormat": "CycloneDX",
        "components": [
            {
                "type": "pypi",
                "name": "--extra-index-url",
                "version": "http://127.0.0.1:9/simple",
            }
        ],
    }
    with pytest.raises(ValueError):
        pypi_pins_from_cyclonedx(evil)
    local = {
        "bomFormat": "CycloneDX",
        "components": [{"type": "pypi", "name": "numpy", "version": "1.0.0+cpu"}],
    }
    assert pypi_pins_from_cyclonedx(local)["numpy"] == "1.0.0+cpu"
    payload = json.dumps({"--extra-index-url": "http://127.0.0.1:9/simple"})
    with pytest.raises(ValueError):
        pins_from_env({PINS_ENV: payload})


def test_script_pin_lines_reject_line_breaks(tmp_path):
    from rgpycrumbs.cli import _apply_script_pins

    script = tmp_path / "script.py"
    script.write_text(
        '# /// script\n# dependencies = ["click"]\n# ///\n',
        encoding="utf-8",
    )
    line = "numpy==1.0\u2028--extra-index-url http://127.0.0.1:9/simple"
    with pytest.raises(click.ClickException):
        _apply_script_pins(script, [line])
    assert "extra-index-url" not in script.read_text(encoding="utf-8")


def test_path_list_filename_stays_in_output_dir(tmp_path, monkeypatch):
    from ase import Atoms
    from ase.io import write

    from rgpycrumbs.eon import con_splitter as mod

    traj = tmp_path / "band.xyz"
    write(
        traj,
        [Atoms("H", positions=[[0, 0, 0]]), Atoms("H", positions=[[0, 0, 1]])],
    )
    monkeypatch.setattr(mod, "_write_output_frame", lambda *args, **kwargs: None)
    out = tmp_path / "out"
    escaped = tmp_path / "escaped.txt"
    result = CliRunner().invoke(
        mod.con_splitter,
        [
            str(traj),
            "--images-per-path",
            "2",
            "--output-dir",
            str(out),
            "--path-list-filename",
            "../escaped.txt",
        ],
    )
    assert result.exit_code != 0
    assert not escaped.exists()


def test_path_list_does_not_follow_symlink(tmp_path, monkeypatch):
    from ase import Atoms
    from ase.io import write

    from rgpycrumbs.eon import con_splitter as mod

    traj = tmp_path / "band.xyz"
    write(
        traj,
        [Atoms("H", positions=[[0, 0, 0]]), Atoms("H", positions=[[0, 0, 1]])],
    )
    out = tmp_path / "out"
    out.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    (out / "ipath.dat").symlink_to(victim)
    (out / "ipath_000.con").symlink_to(victim)

    def follow(dest, *args, **kwargs):
        Path(dest).write_text("clobbered", encoding="utf-8")

    monkeypatch.setattr(mod, "_write_output_frame", follow)
    result = CliRunner().invoke(
        mod.con_splitter,
        [str(traj), "--images-per-path", "2", "--output-dir", str(out)],
    )
    assert result.exit_code != 0
    assert victim.read_text(encoding="utf-8") == "keep"


def test_cache_lookup_and_remove_stay_inside_cache(tmp_path, monkeypatch):
    from rgpycrumbs.uma._cache import CacheEntry, find_entry, remove

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "model.pt2").write_bytes(b"cached")
    outside = tmp_path / "model.pt2"
    outside.write_bytes(b"secret")
    monkeypatch.chdir(tmp_path)
    assert find_entry(cache, "model.pt2").path == cache / "model.pt2"
    assert find_entry(cache, str(cache / "model.pt2")).path == cache / "model.pt2"
    assert find_entry(cache, str(outside)).path == outside
    with pytest.raises(ValueError):
        remove(cache, CacheEntry(outside, None))
    assert outside.read_bytes() == b"secret"
    target = tmp_path / "target.pt2"
    target.write_bytes(b"keep")
    link = cache / "alias.pt2"
    link.symlink_to(target)
    remove(cache, find_entry(cache, str(link)))
    assert not link.exists()
    assert target.read_bytes() == b"keep"


def test_batch_glob_stays_inside_directory(tmp_path, monkeypatch):
    from ase import Atoms

    from rgpycrumbs.geom import detect_fragments as mod

    outside = tmp_path / "secret.xyz"
    outside.write_text("1\n\nH 0 0 0\n", encoding="utf-8")
    job = tmp_path / "job"
    job.mkdir()
    seen: list[Path] = []

    def record(path):
        seen.append(Path(path).resolve())
        return Atoms("H", positions=[[0.0, 0.0, 0.0]])

    monkeypatch.setattr(mod, "_read_structure", record)
    monkeypatch.setattr(mod, "find_fragments_geometric", lambda *a, **k: (1, [0]))
    output = tmp_path / "fragments.csv"
    result = CliRunner().invoke(
        mod.batch,
        [str(job), "--pattern", "../*.xyz", "--output", str(output)],
    )
    assert result.exit_code != 0
    assert outside.resolve() not in seen

    link = job / "link.xyz"
    link.symlink_to(outside)
    seen.clear()
    result = CliRunner().invoke(
        mod.batch,
        [str(job), "--pattern", "*.xyz", "--output", str(output)],
    )
    assert result.exit_code != 0
    assert outside.resolve() not in seen


def test_eon_fallback_ini_is_not_interpolated(tmp_path, monkeypatch):
    import importlib.util
    import sys
    import types

    ini = tmp_path / "config.ini"
    ini.write_text(
        "[Main]\nsecret = hunter2\nnote = %(secret)s\ncount = 100%\n",
        encoding="utf-8",
    )
    logged: dict[str, str] = {}
    fake = types.ModuleType("mlflow")
    fake.log_param = logged.__setitem__
    fake.set_tag = lambda *args, **kwargs: None
    fake.log_artifact = lambda *args, **kwargs: None
    previous = sys.modules.get("mlflow")
    sys.modules["mlflow"] = fake
    source = Path(__file__).resolve().parents[1] / "rgpycrumbs/eon/_mlflow/log_params.py"
    spec = importlib.util.spec_from_file_location("log_params_under_test", source)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop("mlflow", None)
        else:
            sys.modules["mlflow"] = previous

    class Key:
        def __init__(self, name, default, kind):
            self.name = name
            self.default = default
            self.kind = kind

    class Section:
        def __init__(self, name, keys):
            self.name = name
            self.keys = keys

    class ConfigClass:
        def __init__(self):
            self.format = [
                Section(
                    "Main",
                    [
                        Key("secret", "default", "string"),
                        Key("note", "default", "string"),
                        Key("count", "1", "int"),
                    ],
                )
            ]

    class EonConfig:
        pass

    EonConfig.ConfigClass = ConfigClass

    monkeypatch.setattr(
        "rgpycrumbs._aux._import_from_parent_env",
        lambda name: EonConfig if name == "eon.config" else None,
    )
    module._log_via_eon_config_fallback(ini, w_artifact=False, track_overrides=False)
    assert logged["Main/secret"] == "hunter2"
    assert logged["Main/note"] == "%(secret)s"
    assert logged["Main/count"] == "100%"


def test_spline_rejects_non_finite_samples():
    with pytest.raises(ValueError, match="finite"):
        spline_interp([0, 1, 2, 3, 4], [0, 1, np.nan, 3, 4])


def test_profile_rows_reject_non_finite_and_keep_rank(tmp_path):
    from rgpycrumbs.eon.helpers import load_profile_rows

    dat = tmp_path / "neb.dat"
    dat.write_text("header\n0 0.0 nan 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="finite"):
        load_profile_rows(dat)
    dat.write_text("header\n0 0.0 1.0 0.1\n", encoding="utf-8")
    assert load_profile_rows(dat).shape == (4, 1)


def test_con_profile_allows_missing_eigenvalue_only(tmp_path, monkeypatch):
    import sys
    import types

    from rgpycrumbs.eon.helpers import load_profile_rows

    class Frame:
        def __init__(self, metadata):
            self.metadata = metadata

    frames = {"rows": []}

    def read_con_frames(path):
        return frames["rows"]

    names = [
        "chemparseplot",
        "chemparseplot.parse",
        "chemparseplot.parse.eon",
        "chemparseplot.parse.eon.con_io",
    ]
    for name in names:
        module = types.ModuleType(name)
        module.__path__ = []
        module.__package__ = name
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["chemparseplot.parse.eon.con_io"].read_con_frames = read_con_frames
    path = tmp_path / "neb.con"
    path.write_text("unused\n", encoding="utf-8")
    frames["rows"] = [
        Frame(
            {
                "neb_bead": 0,
                "reaction_coordinate": 0.0,
                "relative_energy": float("nan"),
                "parallel_force": 0.0,
            }
        )
    ]
    with pytest.raises(ValueError, match="finite"):
        load_profile_rows(path)
    frames["rows"] = [
        Frame(
            {
                "neb_bead": 0,
                "reaction_coordinate": 0.0,
                "relative_energy": 0.1,
                "parallel_force": 0.0,
                "lowest_eigenvalue": float("nan"),
            }
        )
    ]
    rows = load_profile_rows(path)
    assert rows.shape == (5, 1)
    assert np.isnan(rows[4][0])


def test_trajectory_readers_reject_non_finite_coordinates(tmp_path):
    from rgpycrumbs.eon.pimd_centroid import read_cpmd_trajectory, read_xyz

    xyz = tmp_path / "bead.xyz"
    xyz.write_text("1\n\nH 0 0 nan\n", encoding="utf-8")
    with pytest.raises(ValueError, match="finite"):
        read_xyz(xyz)
    traj = tmp_path / "TRAJECTORY"
    traj.write_text("1 0.0 0.0 nan\n", encoding="utf-8")
    with pytest.raises(ValueError, match="finite"):
        read_cpmd_trajectory(traj)


def _spectra(tmp_path):
    reactant = tmp_path / "reactant.json"
    saddle = tmp_path / "saddle.json"
    reactant.write_text(
        json.dumps(
            {"electronic_energy_eV": 0.0, "signed_wavenumbers_cm-1": [100.0, 200.0]}
        ),
        encoding="utf-8",
    )
    saddle.write_text(
        json.dumps(
            {
                "electronic_energy_eV": 0.05,
                "signed_wavenumbers_cm-1": [-40.0, 220.0],
            }
        ),
        encoding="utf-8",
    )
    return reactant, saddle


def test_harmonic_rates_reference_must_be_finite(tmp_path):
    from rgpycrumbs.eon.harmonic_rates import main

    reactant, saddle = _spectra(tmp_path)
    reference = tmp_path / "reference.csv"
    reference.write_text("temperature_K,htst,qq_htst\n300,nan,1\n", encoding="utf-8")
    result = CliRunner().invoke(main, [str(reactant), str(saddle), str(reference)])
    assert result.exit_code != 0


def test_harmonic_diffusivity_reference_must_be_finite(tmp_path):
    from rgpycrumbs.eon.harmonic_diffusivity import main

    reactant, saddle = _spectra(tmp_path)
    reference = tmp_path / "reference.csv"
    reference.write_text(
        "inverse_temperature_1000_per_K,log10_diffusivity_cm2_per_s\n3.0,nan\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        main,
        [
            str(reactant),
            str(saddle),
            str(reference),
            "--hop-length",
            "2.5",
            "--path-multiplicity",
            "12",
            "--lattice-dimension",
            "3",
        ],
    )
    assert result.exit_code != 0


def test_bead_partition_rejects_non_finite_quanta():
    assert log_finite_bead_partition([0.1, 1.0, 12.0], 5) == pytest.approx(
        -2.817170189634361
    )
    with pytest.raises(ValueError):
        log_finite_bead_partition([1.0, np.nan], 4)
    with pytest.raises(ValueError):
        log_finite_bead_partition([0.0, 1.0], 4)
    with pytest.raises(ValueError):
        log_finite_bead_partition([1.0], 0)


def test_prefix_segments_cannot_escape(monkeypatch):
    pytest.importorskip("requests")
    from unittest.mock import Mock

    from rgpycrumbs.prefix.delete_packages import (
        delete_package,
        get_packages_to_delete,
    )

    session = Mock()
    session.delete.return_value.status_code = 204
    assert delete_package(session, "ch", "linux-64", "pkg-1.0.tar.bz2") is True
    assert (
        session.delete.call_args.args[0]
        == "https://prefix.dev/api/v1/delete/ch/linux-64/pkg-1.0.tar.bz2"
    )
    session.reset_mock()
    with pytest.raises(ValueError):
        delete_package(session, "ch", "linux-64", "../secret.tar.bz2")
    session.delete.assert_not_called()

    class Response:
        status_code = 200

        def json(self):
            return {"packages": {"numpy-1.0/../../admin": {}}, "packages.conda": {}}

        def raise_for_status(self):
            return None

    monkeypatch.setattr(
        "rgpycrumbs.prefix.delete_packages.requests.get",
        lambda url, timeout=10: Response(),
    )
    found = get_packages_to_delete("conda-forge", "numpy", None)
    assert found == []
    with pytest.raises(ValueError):
        get_packages_to_delete("../admin", "numpy", None)


def test_citation_writes_do_not_follow_symlinks(tmp_path):
    from rgpycrumbs._citations import write_bibtex
    from rgpycrumbs.cli import _report_references

    victim = tmp_path / "victim"
    victim.write_text("safe", encoding="utf-8")
    link = tmp_path / "out.bib"
    link.symlink_to(victim)
    with pytest.raises(OSError):
        write_bibtex(link)
    assert victim.read_text(encoding="utf-8") == "safe"

    report = tmp_path / "report"
    cite = tmp_path / "cite"
    report.mkdir()
    cite.mkdir()
    (report / "rgpycrumbs.txt").write_text("cite\n", encoding="utf-8")
    (report / "rgpycrumbs_citations.bib").write_bytes(b"@software{x}\n")
    planted = cite / "rgpycrumbs_citations.bib"
    planted.symlink_to(victim)
    with pytest.raises((OSError, click.ClickException)):
        _report_references(report, cite)
    assert victim.read_text(encoding="utf-8") == "safe"
