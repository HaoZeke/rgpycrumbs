#!/usr/bin/env python3
"""Draw a QMCPACK timer tree, and its difference from a second run.

.. versionadded:: 1.15.0

PROFILE is the standard output of a QMCPACK run built with timers, or its
``<project>.info.xml``. ``<prefix>-icicle`` has one row per stack level and
boxes as wide as the inclusive time of each timer. ``--against OTHER`` adds
``<prefix>-diff``: timers matched by their path in the tree, as bars of OTHER
less PROFILE in inclusive seconds, largest change first. The comparison uses
inclusive time only. Exclusive time is not comparable between trees of
different shape: a timer added inside a region takes its seconds out of the
exclusive column of the parent, so the parent reads faster at the same cost::

    rgpycrumbs qmcpack plt-timers develop.out --against branch.out -o figs/dmc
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
from chemparseplot.parse.qmcpack import read_timers
from chemparseplot.plot.provenance import file_sha256, save_with_provenance
from chemparseplot.plot.qmcpack import plot_timer_diff, plot_timer_icicle

try:
    from rgpycrumbs._aux import warn_on_direct_script_import
except ImportError:  # pragma: no cover - script copy without the package root
    warn_on_direct_script_import = None

if warn_on_direct_script_import is not None:
    warn_on_direct_script_import(__name__, "rgpycrumbs qmcpack plt-timers")


@click.command()
@click.argument("profile", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    "prefix",
    required=True,
    type=click.Path(path_type=Path),
    help="Output prefix; the panel name and format are appended.",
)
@click.option(
    "--against",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Output or info.xml of a second run; adds the -diff figure.",
)
@click.option("--label", default="before", show_default=True, help="Name of PROFILE.")
@click.option(
    "--against-label", default="after", show_default=True, help="Name of --against."
)
@click.option("--top", type=int, default=20, show_default=True, help="Rows of -diff.")
@click.option(
    "--min-delta",
    type=float,
    default=0.0,
    show_default=True,
    help="Seconds; -diff leaves out timers that changed by less.",
)
@click.option(
    "--highlight",
    "highlight",
    multiple=True,
    help="Substring of timer names to mark in -icicle (repeatable).",
)
@click.option("--title", default=None, help="Title of -icicle.")
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["png", "pdf", "svg"]),
    default="png",
    show_default=True,
)
@click.option("--dpi", type=int, default=200, show_default=True)
def main(
    *,
    profile,
    prefix,
    against,
    label,
    against_label,
    top,
    min_delta,
    highlight,
    title,
    fmt,
    dpi,
):
    """Draw the timer tree of PROFILE."""
    hashes = {profile.name: file_sha256(profile)}
    try:
        root = read_timers(profile)
        figs = {"icicle": plot_timer_icicle(root, title=title, highlight=highlight)}
        if against is not None:
            hashes[against.name] = file_sha256(against)
            figs["diff"] = plot_timer_diff(
                root,
                read_timers(against),
                labels=(label, against_label),
                top=top,
                min_delta_s=min_delta,
            )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    command = " ".join(["rgpycrumbs", "qmcpack", "plt-timers", *sys.argv[1:]])
    for panel, fig in figs.items():
        out = prefix.with_name(f"{prefix.name}-{panel}.{fmt}")
        save_with_provenance(fig, out, {}, command=command, hashes=hashes, dpi=dpi)
        click.echo(out)


if __name__ == "__main__":
    main()
