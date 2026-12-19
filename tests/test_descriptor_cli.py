# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rgoswami@ieee.org>
# SPDX-License-Identifier: MIT
"""Descriptor command discovery, help routing, Click parsing, and smoke runs."""

from __future__ import annotations

import importlib
from pathlib import Path
from unittest.mock import patch

import click
import pytest
from click.testing import CliRunner
from packaging.requirements import Requirement

from rgpycrumbs._aux import _DEPENDENCY_MAP
from rgpycrumbs.cli import _PEP_723_BLOCK

try:
    import tomllib
except ImportError:
    import tomli as tomllib

pytestmark = [
    pytest.mark.pure,
    pytest.mark.filterwarnings("ignore:.*is a dispatched PEP 723 script.*:UserWarning"),
]

ROOT = Path(__file__).resolve().parent.parent
DESCRIPTOR = ROOT / "rgpycrumbs" / "descriptor"

# stem, positional inputs, extra argv, input is a directory
SPECS = [
    ("plt_scaling", 1, ["--geometry", "cluster"], False),
    ("plt_conditioning", 1, [], False),
    ("plt_neb_costs", 1, ["--title", "Costs"], False),
    ("plt_ablation", 1, [], False),
    ("plt_relax", 1, [], False),
    ("plt_sparse", 1, [], False),
    ("plt_profiles", 1, [], False),
    ("plt_multisaddle", 2, [], False),
    ("plt_spectral", 2, [], False),
    ("plt_ladder", 4, [], False),
    ("plt_mep", 1, ["--panel", "soap:cart:HCN"], False),
    ("plt_atlas", 1, ["--band", "key:Title"], False),
    ("plt_landscape", 1, ["--panel", "soap:cart:oci:Title"], False),
    ("pack_corpus", 0, ["--pattern", "*.con"], True),
]
STEMS = [spec[0] for spec in SPECS]
DISPLAYS = [stem.replace("_", "-") for stem in STEMS]


def test_pep723_requires_the_descriptor_release():
    scripts = [path for path in DESCRIPTOR.glob("*.py") if path.name != "__init__.py"]
    assert len(scripts) == len(SPECS)
    expected = Requirement(_DEPENDENCY_MAP["chemparseplot.plot.descriptor"])
    assert {bound.operator for bound in expected.specifier} == {">=", "<"}
    for path in scripts:
        text = path.read_text(encoding="utf-8")
        (block,) = (m for m in _PEP_723_BLOCK.finditer(text) if m["type"] == "script")
        meta = tomllib.loads(
            "".join(line[2:] for line in block["content"].splitlines(True))
        )
        deps = (Requirement(spec) for spec in meta["dependencies"])
        (found,) = (dep for dep in deps if dep.name == expected.name)
        assert found == Requirement(f"{expected.name}{expected.specifier}"), path


def test_descriptor_group_lists_every_script():
    from rgpycrumbs.cli import _get_scripts_in_folder, main

    assert _get_scripts_in_folder("descriptor") == sorted(STEMS)
    result = CliRunner().invoke(main, ["descriptor", "--help"])
    assert result.exit_code == 0, result.output
    for display in DISPLAYS:
        assert display in result.output
    assert "__init__" not in result.output


@pytest.mark.parametrize(("stem", "display"), list(zip(STEMS, DISPLAYS, strict=True)))
@patch("rgpycrumbs.cli.subprocess.run")
def test_help_routes_to_the_script(mock_run, stem, display):
    from rgpycrumbs.cli import main

    result = CliRunner().invoke(main, ["descriptor", display, "--help"])
    assert result.exit_code == 0, result.exception or result.output
    argv = mock_run.call_args.args[0]
    assert any(str(part).endswith(f"descriptor/{stem}.py") for part in argv)
    assert argv[-1] == "--help"


@pytest.mark.parametrize("spec", SPECS, ids=DISPLAYS)
def test_click_parses_without_drawing(spec, tmp_path):
    stem, n_files, extra, directory = spec
    module = importlib.import_module(f"rgpycrumbs.descriptor.{stem}")
    if directory:
        source = tmp_path / "cons"
        source.mkdir()
        inputs = [str(source)]
    else:
        inputs = []
        for index in range(n_files):
            path = tmp_path / f"in-{index}.csv"
            path.write_text("a,b\n1,2\n", encoding="utf-8")
            inputs.append(str(path))
    output = tmp_path / "out.pdf"
    missing = CliRunner().invoke(module.main, [])
    assert missing.exit_code != 0
    help_result = CliRunner().invoke(module.main, ["--help"])
    assert help_result.exit_code == 0, help_result.output
    assert "-o" in help_result.output

    ctx = module.main.make_context(stem, [*inputs, "-o", str(output), *extra])
    assert ctx.params["output"] == output
    if stem == "pack_corpus":
        assert ctx.params["pattern"] == "*.con"
        assert ctx.params["con_dir"] == tmp_path / "cons"
        return
    assert ctx.params["journal"] == "natcompsci"
    assert ctx.params["theme"] == "ruhi"
    assert ctx.params["dpi"] == 600
    if stem == "plt_scaling":
        assert ctx.params["geometry"] == "cluster"
    if stem == "plt_neb_costs":
        assert ctx.params["title"] == "Costs"
    if stem == "plt_mep":
        assert ctx.params["panel_specs"] == ("soap:cart:HCN",)


def test_panel_and_band_spec_parsers(tmp_path):
    from rgpycrumbs.descriptor import plt_atlas, plt_landscape, plt_mep

    band = plt_atlas._parse_band("claisen:Claisen:70", tmp_path)
    assert band == {
        "key": "claisen",
        "title": "Claisen",
        "elev": 70.0,
        "source": tmp_path,
    }
    with pytest.raises(click.BadParameter):
        plt_atlas._parse_band("missing_colon", tmp_path)

    mep = plt_mep._parse_panel("soap:cart:HCN", tmp_path)
    assert mep["key"] == "soap"
    assert mep["ref_key"] == "cart"
    assert mep["title"] == "HCN"
    with pytest.raises(click.BadParameter):
        plt_mep._parse_panel("missing_colon", tmp_path)

    landscape = plt_landscape._parse_panel("s:c::Title", tmp_path)
    assert landscape["oci_key"] is None
    assert landscape["title"] == "Title"
    with pytest.raises(click.BadParameter):
        plt_landscape._parse_panel("only:two", tmp_path)


def test_plt_scaling_smoke_with_chemparseplot(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    pytest.importorskip("chemparseplot.plot.descriptor")

    import matplotlib

    matplotlib.use("Agg")

    from rgpycrumbs.descriptor import plt_scaling

    csv_path = tmp_path / "scaling.csv"
    csv_path.write_text(
        "geometry,descriptor,variant,n_atoms,jac_ms,jac_over_eval\n"
        "fcc_pbc,soap,n4_l4_rc4.5,16,1.0,1.2\n"
        "fcc_pbc,soap,n4_l4_rc4.5,64,4.0,1.5\n",
        encoding="utf-8",
    )
    out = tmp_path / "scaling.png"
    result = CliRunner().invoke(
        plt_scaling.main,
        [str(csv_path), "-o", str(out), "--dpi", "100"],
    )
    assert result.exit_code == 0, result.exception or result.output
    assert out.is_file()
    assert out.stat().st_size > 0
