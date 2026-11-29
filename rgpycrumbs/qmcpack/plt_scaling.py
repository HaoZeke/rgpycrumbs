#!/usr/bin/env python3
"""Draw strong or weak scaling of QMCPACK runs from run records.

.. versionadded:: 1.15.0

RECORDS is a JSON-lines file, one run per line with ``case``, ``layout``,
``walkers``, ``crowds``, ``nodes``, ``wall_s``, ``energy``, ``energy_err`` and
``timers``; repeats of a configuration are separate lines. One series per
case and layout. ``<prefix>-strong`` (or ``-weak`` with ``--kind weak``) has
speedup against nodes with the ideal line, and efficiency, both with the
standard deviation over repeats as bars. Speedup is relative to the smallest
node count of each series::

    rgpycrumbs qmcpack plt-scaling runs.jsonl --case nio-s16 -o figs/nio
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
from chemparseplot.parse.qmcpack import read_run_records, scaling_series
from chemparseplot.plot.provenance import file_sha256, save_with_provenance
from chemparseplot.plot.qmcpack import plot_scaling_panels

try:
    from rgpycrumbs._aux import warn_on_direct_script_import
except ImportError:  # pragma: no cover - script copy without the package root
    warn_on_direct_script_import = None

if warn_on_direct_script_import is not None:
    warn_on_direct_script_import(__name__, "rgpycrumbs qmcpack plt-scaling")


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
@click.option(
    "--kind",
    type=click.Choice(["strong", "weak"]),
    default="strong",
    show_default=True,
    help="strong: fixed work; weak: work grows with nodes.",
)
@click.option("--case", default=None, help="Draw this case only.")
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["png", "pdf", "svg"]),
    default="png",
    show_default=True,
)
@click.option("--dpi", type=int, default=200, show_default=True)
def main(*, records, prefix, kind, case, fmt, dpi):
    """Draw scaling figures from RECORDS."""
    hashes = {records.name: file_sha256(records)}
    try:
        series = scaling_series(read_run_records(records), kind=kind, case=case)
        figs = {kind: plot_scaling_panels(series)}
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    command = " ".join(["rgpycrumbs", "qmcpack", "plt-scaling", *sys.argv[1:]])
    for panel, fig in figs.items():
        out = prefix.with_name(f"{prefix.name}-{panel}.{fmt}")
        save_with_provenance(fig, out, {}, command=command, hashes=hashes, dpi=dpi)
        click.echo(out)


if __name__ == "__main__":
    main()
