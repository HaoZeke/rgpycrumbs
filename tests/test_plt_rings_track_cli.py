# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Dispatcher route for the primitive-ring trajectory."""

from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner
from packaging.requirements import Requirement

from rgpycrumbs._aux import _DEPENDENCY_MAP
from rgpycrumbs.cli import _PEP_723_BLOCK

try:
    import tomllib
except ImportError:
    import tomli as tomllib


def _metadata(script):
    text = script.read_text(encoding="utf-8")
    (block,) = (m for m in _PEP_723_BLOCK.finditer(text) if m["type"] == "script")
    meta = tomllib.loads("".join(line[2:] for line in block["content"].splitlines(True)))
    deps = [Requirement(spec) for spec in meta["dependencies"]]
    return meta["requires-python"], {dep.name: dep for dep in deps}


def test_plt_rings_track_declares_the_wheel():
    geom = Path(__file__).resolve().parents[1] / "rgpycrumbs" / "geom"
    python, track = _metadata(geom / "plt_rings_track.py")
    draw_python, draw = _metadata(geom / "plt_rings.py")
    assert python == draw_python
    assert track["pydseamslib"] == draw["pydseamslib"]
    assert (
        track["chemparseplot"].specifier
        == Requirement(_DEPENDENCY_MAP["chemparseplot"]).specifier
    )
    assert track["chemparseplot"].url is None
    assert track["chemparseplot"].marker is None


@patch("rgpycrumbs.cli.subprocess.run")
def test_plt_rings_track_help_routes_through_dispatcher(mock_run, monkeypatch):
    from rgpycrumbs.cli import main

    monkeypatch.setattr("rgpycrumbs.cli.Path.is_file", lambda self: True)
    monkeypatch.setattr("rgpycrumbs.cli._uv_editable_sources", lambda: [])

    result = CliRunner().invoke(main, ["geom", "plt-rings-track", "--help"])
    assert result.exit_code == 0, result.exception or result.output

    command = mock_run.call_args.args[0]
    assert any(str(part).endswith("geom/plt_rings_track.py") for part in command)
    assert command[-1] == "--help"
