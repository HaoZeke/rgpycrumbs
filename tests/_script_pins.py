# SPDX-License-Identifier: MIT
"""Observe the actual PEP 723 input at the subprocess boundary."""

from pathlib import Path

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
