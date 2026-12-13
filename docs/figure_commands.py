"""Render tutorial figures by running the commands printed on the pages.

Each command is written exactly as it appears in its org page, with ``-o``
naming the bare image file. The result is copied into the matching
``docs/generated`` folder. Every command runs in a fresh empty folder whose
``data`` entry links to ``docs/orgmode/tutorials/data``. The relative data paths
on the pages resolve there, and each command has its own plot cache.
"""

import importlib
import os
import re
import shlex
import shutil
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
from click.testing import CliRunner

DOCS = Path(__file__).resolve().parent
TUTORIALS = DOCS / "orgmode" / "tutorials"
MODULES = {
    "plt-neb": "rgpycrumbs.eon.plt_neb",
    "plt-saddle": "rgpycrumbs.eon.plt_saddle",
    "plt-min": "rgpycrumbs.eon.plt_min",
}
NEB_INPUTS = (
    '--input-dat-pattern "data/diels_alder/neb_*.dat" '
    '--input-path-pattern "data/diels_alder/neb_path_*.con" '
    "--con-file data/diels_alder/neb.con --sp-file data/diels_alder/sp.con"
)


def _flatten(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\\\n", " "))


def render(pages: dict[str, list[str]], out_dir: Path) -> None:
    """Run every ``rgpycrumbs eon <tool>`` command and save its figure.

    Each command must appear on its page and produce a new image. A failed
    render leaves any existing preview in the documentation tree intact.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("RGPYCRUMBS_SUPPRESS_SCRIPT_IMPORT_WARNING", "1")
    runner = CliRunner()
    failed = []
    for page, commands in pages.items():
        text = _flatten((TUTORIALS / page).read_text())
        for command in commands:
            program, group, tool, *args = shlex.split(command)
            if (program, group) != ("rgpycrumbs", "eon") or tool not in MODULES:
                raise SystemExit(f"not an rgpycrumbs eon plot command: {command}")
            slot = args.index("-o") + 1
            target = out_dir / args[slot]
            cli = importlib.import_module(MODULES[tool]).main
            on_page = _flatten(command) in text
            with runner.isolated_filesystem():
                Path("data").symlink_to(TUTORIALS / "data")
                result = runner.invoke(cli, args)
                plt.close("all")
                image = Path(args[slot])
                ok = (
                    result.exit_code == 0
                    and image.is_file()
                    and image.stat().st_size > 0
                    and on_page
                    and "Skipping step" not in result.output
                )
                if ok:
                    shutil.copyfile(image, target)
            if ok:
                print(f"OK: {command}")
            else:
                print(f"FAIL (exit {result.exit_code}, on {page}: {on_page}): {command}")
                print(result.output)
                failed.append(target.name)
            if result.exception is not None and result.exit_code != 0:
                traceback.print_exception(result.exception)
    if failed:
        raise SystemExit(f"{len(failed)} figure(s) failed: {', '.join(failed)}")
