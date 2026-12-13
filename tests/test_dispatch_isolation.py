# SPDX-License-Identifier: MIT
"""Command discovery and child import boundaries."""

import os
from pathlib import Path

from rgpycrumbs import cli


def test_prefixed_script_and_library_share_a_name(tmp_path, monkeypatch, capsys):
    package = tmp_path / "site-packages" / "rgpycrumbs"
    group = package / "tools"
    group.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package.parent / "other.py").write_text("")
    (group / "draw_plot.py").write_text("raise AssertionError")
    wrapper = group / "cli_draw_plot.py"
    wrapper.write_text("# /// script\n# dependencies = []\n# ///\n")
    monkeypatch.setattr(cli, "PACKAGE_ROOT", package)
    monkeypatch.setattr(cli, "_uv_editable_sources", lambda: [])
    monkeypatch.setattr(cli, "_prefer_in_env_interpreter", lambda *a, **k: False)
    monkeypatch.setenv("PYTHONPATH", "/opt/explicit" + os.pathsep)
    paths = []

    def inspect(command, *, check, env):
        assert check is True
        assert command[-2:] == ["--value", "private-value"]
        assert Path(command[-3]).name == "cli_draw_plot.py"
        root, extra = env["PYTHONPATH"].split(os.pathsep)
        assert extra == "/opt/explicit"
        paths.append(Path(root))
        assert (paths[0] / "rgpycrumbs" / "__init__.py").exists()
        assert not (paths[0] / "other.py").exists()

    monkeypatch.setattr(cli.subprocess, "run", inspect)
    assert cli._get_scripts_in_folder("tools") == ["draw_plot"]
    cli._dispatch("tools", "draw-plot", ("--value", "private-value"), is_verbose=True)
    assert not paths[0].exists()
    assert "private-value" not in capsys.readouterr().err
