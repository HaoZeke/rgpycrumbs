#!/usr/bin/env python3
"""Draw QMCPACK timers against walker count, one panel per timer.

.. versionadded:: 1.15.0

RECORDS is the JSON-lines file of ``plt-scaling``. ``<prefix>-timers`` has a
panel per name in the ``timers`` object of the records, seconds against
walkers on a shared logarithmic axis, one line per layout with the standard
deviation over repeats as bars. ``--timer NAME`` picks and orders the panels;
by default every timer is drawn, the largest first::

    rgpycrumbs qmcpack plt-walkers runs.jsonl --timer DMCBatched --timer Startup -o figs/nio
"""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "click>=8.1",
#   "numpy>=1.26",
#   "matplotlib>=3.8.2",
#   "pint>=0.22",
#   "cmcrameri>=1.7",
#   "chemparseplot @ git+https://github.com/HaoZeke/chemparseplot@03ee7c5f198cb775fa8f7f64682a3e32495c0fac",
# ]
# ///

from __future__ import annotations

import sys
from pathlib import Path

import click
from chemparseplot.parse.qmcpack import read_run_records
from chemparseplot.plot.provenance import file_sha256, save_with_provenance
from chemparseplot.plot.qmcpack import plot_timers_by_walkers

try:
    from rgpycrumbs._aux import warn_on_direct_script_import
except ImportError:  # pragma: no cover - script copy without the package root
    warn_on_direct_script_import = None

if warn_on_direct_script_import is not None:
    warn_on_direct_script_import(__name__, "rgpycrumbs qmcpack plt-walkers")


@click.command()
@click.argument("records", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    "prefix",
    required=True,
    type=click.Path(path_type=Path),
    help="Output prefix; the panel name and format are appended.",
)
@click.option("--timer", "timers", multiple=True, help="Timer to draw (repeatable).")
@click.option("--case", default=None, help="Draw this case only.")
@click.option("--ncols", type=int, default=3, show_default=True, help="Panels per row.")
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["png", "pdf", "svg"]),
    default="png",
    show_default=True,
)
@click.option("--dpi", type=int, default=200, show_default=True)
def main(*, records, prefix, timers, case, ncols, fmt, dpi):
    """Draw per-timer panels from RECORDS."""
    hashes = {records.name: file_sha256(records)}
    try:
        figs = {
            "timers": plot_timers_by_walkers(
                read_run_records(records),
                timers=list(timers) or None,
                case=case,
                ncols=ncols,
            )
        }
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    command = " ".join(["rgpycrumbs", "qmcpack", "plt-walkers", *sys.argv[1:]])
    for panel, fig in figs.items():
        out = prefix.with_name(f"{prefix.name}-{panel}.{fmt}")
        save_with_provenance(fig, out, {}, command=command, hashes=hashes, dpi=dpi)
        click.echo(out)


if __name__ == "__main__":
    main()
