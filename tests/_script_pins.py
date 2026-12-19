# SPDX-License-Identifier: MIT
"""Observe the actual PEP 723 input at the subprocess boundary."""

from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

try:
    import tomllib
except ImportError:
    import tomli as tomllib


def capture_constraints(tmp_path, monkeypatch, mock_run):
    root = tmp_path / "source" / "rgpycrumbs"
    group = root / "group"
    group.mkdir(parents=True)
    source = group / "script.py"
    source.write_text(
        '# /// script\n# dependencies = ["click"]\n'
        '# [tool.uv.sources]\n# sibling = {path = "."}\n# ///\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("rgpycrumbs.cli.PACKAGE_ROOT", root)
    resolved = []

    def capture(command, *, check, env):
        assert check is True
        staged = Path(command[command.index("--script") + 1])
        assert staged != source
        assert "constraint-dependencies" not in source.read_text(encoding="utf-8")
        block = staged.read_text(encoding="utf-8").splitlines()[1:-1]
        data = tomllib.loads("\n".join(line.removeprefix("# ") for line in block))
        assert data["dependencies"] == ["click"]
        settings = data["tool"]["uv"]
        assert settings["sources"]["sibling"] == {"path": "."}
        resolved.extend(settings["constraint-dependencies"])
        assert Path(env["UV_CONSTRAINT"]).read_text().splitlines() == resolved

    mock_run.side_effect = capture
    return resolved


def assert_published_plotter(block):
    """Require the shared PyPI range and the plotting extra in a script header."""
    from rgpycrumbs._aux import _DEPENDENCY_MAP

    lines = (line.removeprefix("# ") for line in block.splitlines())
    header = tomllib.loads("\n".join(lines))
    shared = Requirement(_DEPENDENCY_MAP["chemparseplot"])
    deps = map(Requirement, header["dependencies"])
    (plotter,) = [req for req in deps if canonicalize_name(req.name) == shared.name]
    assert plotter.url is None
    assert plotter.marker is None
    assert "plot" in plotter.extras
    assert plotter.specifier == shared.specifier
    sources = header.get("tool", {}).get("uv", {}).get("sources", {})
    assert shared.name not in {canonicalize_name(key) for key in sources}
