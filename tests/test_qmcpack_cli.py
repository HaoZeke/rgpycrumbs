# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Dispatcher routes and options of the QMCPACK figure commands.

``tests/fixtures/qmcpack`` holds reference outputs of the QMCPACK source tree
(https://github.com/QMCPACK/qmcpack, UIUC/NCSA licence), cut to a few kB: the
timer tables of ``tests/molecules/H4_ae/batched-hybrid_ref/qmcpack.out`` and
``tests/estimator/acforce/qmc-ref/vmc.fast.out``, ``vmc.info.xml`` of the
nexus ``diamond_twist`` test, 16 blocks of the nexus ``diamond_gamma``
``dmc.s001.scalar.dat`` and 32 steps of the lab 3 ``ts-h2o.s001.dmc.dat``.
Run records and the time-step table are synthetic.
"""

import importlib.util
import json
import re
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures" / "qmcpack"
COMMANDS = ["plt-timers", "plt-energy", "plt-scaling", "plt-walkers", "plt-timestep"]


def _script(command):
    return ROOT / "rgpycrumbs" / "qmcpack" / f"{command.replace('-', '_')}.py"


@pytest.mark.parametrize("command", COMMANDS)
def test_inline_metadata_uses_the_published_plotter(command):
    from tests._script_pins import assert_published_plotter

    text = _script(command).read_text()
    block = text.split("# /// script")[1].split("# ///")[0]
    assert 'requires-python = ">=3.11"' in block
    assert_published_plotter(block)
    assert "sys.path" not in text


@pytest.mark.parametrize("command", COMMANDS)
def test_command_imports_the_plotting_api(command):
    result = CliRunner().invoke(_load(command), ["--help"])
    assert result.exit_code == 0, result.exception or result.output
    assert "--help" in result.output


def test_the_dispatcher_lists_every_command():
    from rgpycrumbs.cli import main

    assert sorted(main.commands["qmcpack"].commands) == sorted(COMMANDS)


@pytest.mark.parametrize("command", COMMANDS)
@patch("rgpycrumbs.cli.subprocess.run")
def test_help_routes_through_dispatcher(mock_run, command, monkeypatch):
    from rgpycrumbs.cli import main

    monkeypatch.setattr("rgpycrumbs.cli.Path.is_file", lambda self: True)
    monkeypatch.setattr("rgpycrumbs.cli._uv_editable_sources", lambda: [])

    result = CliRunner().invoke(main, ["qmcpack", command, "--help"])
    assert result.exit_code == 0, result.exception or result.output
    cmd = mock_run.call_args.args[0]
    assert any(str(p).endswith(f"qmcpack/{command.replace('-', '_')}.py") for p in cmd)
    assert cmd[-1] == "--help"


def _load(command):
    pytest.importorskip("chemparseplot.plot.qmcpack")
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location(f"_q_{command}", _script(command))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


def _run(command, *args):
    return CliRunner().invoke(_load(command), [str(a) for a in args])


def _provenance(path):
    return json.loads(Path(f"{path}.provenance.json").read_text())


def test_timers_writes_the_icicle_with_provenance(tmp_path):
    result = _run(
        "plt-timers",
        FIX / "h4_hybrid_timers.out",
        "-o",
        tmp_path / "t",
        "--format",
        "svg",
    )
    assert result.exit_code == 0, result.output
    out = tmp_path / "t-icicle.svg"
    assert out.is_file()
    assert not (tmp_path / "t-diff.svg").exists()
    assert "VMCBatched" in out.read_text()
    side = _provenance(out)
    assert side["inputs"]["h4_hybrid_timers.out"] and side["output"]["sha256"]


def test_timers_reads_info_xml(tmp_path):
    result = _run("plt-timers", FIX / "vmc.info.xml", "-o", tmp_path / "x")
    assert result.exit_code == 0, result.output
    assert (tmp_path / "x-icicle.png").is_file()


def test_timers_against_adds_the_diff_with_both_inputs(tmp_path):
    result = _run(
        "plt-timers",
        FIX / "acforce_vmc_timers.out",
        "--against",
        FIX / "h4_hybrid_timers.out",
        "--label",
        "acforce",
        "--against-label",
        "h4",
        "-o",
        tmp_path / "d",
        "--format",
        "svg",
    )
    assert result.exit_code == 0, result.output
    text = (tmp_path / "d-diff.svg").read_text()
    assert "Total/VMCBatched" in text
    inputs = _provenance(tmp_path / "d-diff.svg")["inputs"]
    assert set(inputs) == {"acforce_vmc_timers.out", "h4_hybrid_timers.out"}


def test_timers_reports_a_file_without_a_profile(tmp_path):
    result = _run("plt-timers", FIX / "dmc.s001.scalar.dat", "-o", tmp_path / "t")
    assert result.exit_code != 0
    assert "no stack timer profile" in result.output


def test_timers_reports_two_identical_runs(tmp_path):
    f = FIX / "h4_hybrid_timers.out"
    result = _run("plt-timers", f, "--against", f, "-o", tmp_path / "t")
    assert result.exit_code != 0
    assert "no timer differs" in result.output


def test_energy_of_a_dmc_dat_writes_trace_and_population(tmp_path):
    result = _run(
        "plt-energy",
        FIX / "ts-h2o.s001.dmc.dat",
        "--equil",
        "8",
        "--min-blocks",
        "4",
        "-o",
        tmp_path / "e",
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "e-trace.png").is_file()
    assert (tmp_path / "e-population.png").is_file()
    line = result.output.splitlines()[0]
    m = re.match(r"LocalEnergy (-\d+\.\d+) \+/- (\S+) Ha, tau_int", line)
    assert m, line
    # mean of rows 8 to 31 of the fixture
    rows = (FIX / "ts-h2o.s001.dmc.dat").read_text().splitlines()[1:]
    mean = sum(float(r.split()[1]) for r in rows[8:]) / len(rows[8:])
    assert float(m.group(1)) == pytest.approx(mean, abs=1e-7)
    assert 0 < float(m.group(2)) < 0.1


def test_energy_of_a_scalar_dat_has_no_population(tmp_path):
    result = _run(
        "plt-energy",
        FIX / "dmc.s001.scalar.dat",
        "--min-blocks",
        "4",
        "-o",
        tmp_path / "s",
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "s-trace.png").is_file()
    assert not (tmp_path / "s-population.png").exists()
    assert result.output.startswith("LocalEnergy -10.5")


def test_energy_rejects_a_cut_past_the_end_and_too_few_rows(tmp_path):
    f = FIX / "dmc.s001.scalar.dat"
    result = _run("plt-energy", f, "--equil", "16", "-o", tmp_path / "s")
    assert result.exit_code != 0 and "outside the 16 rows" in result.output
    result = _run("plt-energy", f, "--equil", "10", "-o", tmp_path / "s")
    assert result.exit_code != 0 and "at least min_blocks=16" in result.output


def _records(tmp_path):
    rows = []
    for layout, slow in (("24x8", 1.0), ("8x24", 1.2)):
        for nodes, walls in ((1, (90.0, 110.0)), (2, (50.0, 62.5)), (4, (40.0,))):
            rows += [
                {
                    "case": "nio",
                    "layout": layout,
                    "walkers": 256 * nodes,
                    "crowds": 8,
                    "nodes": nodes,
                    "wall_s": w * slow,
                    "energy": -2969.6,
                    "energy_err": 0.3,
                    "timers": {"DMCBatched": 0.8 * w, "Startup": 3.0},
                }
                for w in walls
            ]
    f = tmp_path / "runs.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return f


@pytest.mark.parametrize("kind", ["strong", "weak"])
def test_scaling_writes_the_panel_of_its_kind(tmp_path, kind):
    result = _run(
        "plt-scaling",
        _records(tmp_path),
        "--kind",
        kind,
        "-o",
        tmp_path / "s",
        "--format",
        "svg",
    )
    assert result.exit_code == 0, result.output
    out = tmp_path / f"s-{kind}.svg"
    assert f"{kind} scaling efficiency" in out.read_text()
    assert _provenance(out)["inputs"]["runs.jsonl"]


def test_scaling_reports_an_unknown_case_and_a_bad_record(tmp_path):
    f = _records(tmp_path)
    result = _run("plt-scaling", f, "--case", "co2", "-o", tmp_path / "s")
    assert (
        result.exit_code != 0 and "no run record to scale for case 'co2'" in result.output
    )
    f.write_text('{"case": "nio"}\n')
    result = _run("plt-scaling", f, "-o", tmp_path / "s")
    assert result.exit_code != 0 and "runs.jsonl:1: record lacks" in result.output


def test_walkers_draws_the_named_timers(tmp_path):
    f = _records(tmp_path)
    result = _run("plt-walkers", f, "-o", tmp_path / "w", "--format", "svg")
    assert result.exit_code == 0, result.output
    text = (tmp_path / "w-timers.svg").read_text()
    assert "DMCBatched" in text and "Startup" in text
    result = _run(
        "plt-walkers", f, "--timer", "Startup", "-o", tmp_path / "one", "--format", "svg"
    )
    assert result.exit_code == 0, result.output
    assert "DMCBatched" not in (tmp_path / "one-timers.svg").read_text()
    result = _run("plt-walkers", f, "--timer", "J2", "-o", tmp_path / "w")
    assert result.exit_code != 0 and "none of the timers ['J2']" in result.output


def test_timestep_draws_the_supplied_fit_and_proposals(tmp_path):
    table = tmp_path / "x.json"
    tau = [0.005, 0.01, 0.02, 0.04]
    grid = [0.0, 0.01, 0.02, 0.03, 0.04]
    table.write_text(
        json.dumps(
            {
                "tau": tau,
                "energy": [-17.2 - 0.5 * t for t in tau],
                "energy_err": [4e-4, 3e-4, 2e-4, 2e-4],
                "fit": {
                    "tau": grid,
                    "mean": [-17.2 - 0.5 * t for t in grid],
                    "std": [1e-4 + 1e-3 * t for t in grid],
                },
                "next_tau": [0.03],
            }
        )
    )
    result = _run(
        "plt-timestep", table, "--next", "0.0025", "-o", tmp_path / "t", "--format", "svg"
    )
    assert result.exit_code == 0, result.output
    text = (tmp_path / "t-timestep.svg").read_text()
    assert text.count('id="proposed') == 2
    assert 'id="fit' in text and 'id="band' in text


def test_timestep_rejects_a_malformed_table(tmp_path):
    table = tmp_path / "x.json"
    table.write_text('{"tau": [0.01]}')
    result = _run("plt-timestep", table, "-o", tmp_path / "t")
    assert result.exit_code != 0 and "energy_err" in result.output
    table.write_text('{"tau": [0.01, 0.02], "energy": [-1.0], "energy_err": [0.1]}')
    result = _run("plt-timestep", table, "-o", tmp_path / "t")
    assert result.exit_code != 0 and "must match" in result.output
