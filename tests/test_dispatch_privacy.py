"""Verbose script diagnostics keep option values and positional inputs private."""

from rgpycrumbs.cli import _verbose_arguments


def test_verbose_subcommand_and_flags(tmp_path):
    script = tmp_path / "example.py"
    script.write_text(
        '@main.command("list")\n'
        '@click.option("--cache", "-c")\n'
        '@click.option("--token")\n'
        "def show():\n    raise RuntimeError\n",
        encoding="utf-8",
    )
    args = ["list", "--cache", "/private", "--token=sensitive", "-cvalue", "--", "-c"]
    assert _verbose_arguments(script, args) == [
        "list",
        "--cache",
        "<redacted>",
        "--token=<redacted>",
        "<redacted>",
        "<redacted>",
        "<redacted>",
    ]


def test_unknown_script_does_not_expose_values(tmp_path):
    script = tmp_path / "elsewhere.py"
    assert _verbose_arguments(script, ["token", "--key", "secret"]) == ["<redacted>"] * 3
