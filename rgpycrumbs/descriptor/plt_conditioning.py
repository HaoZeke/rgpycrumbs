#!/usr/bin/env python3
"""Plot pullback Tikhonov conditioning across raw and normalized charts.

.. versionadded:: 1.17.0

Example::

    rgpycrumbs descriptor plt-conditioning cond.csv -o figs/fig_conditioning.pdf
"""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "click>=8.1",
#   "numpy>=1.26",
#   "pandas>=2.0",
#   "matplotlib>=3.8.2",
#   "chemparseplot>=1.18.0,<2",
# ]
# ///

from __future__ import annotations

import sys
from pathlib import Path

import click

try:
    from rgpycrumbs._aux import warn_on_direct_script_import
except ImportError:  # pragma: no cover
    warn_on_direct_script_import = None

if warn_on_direct_script_import is not None:
    warn_on_direct_script_import(__name__, "rgpycrumbs descriptor plt-conditioning")


@click.command()
@click.argument("table", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(path_type=Path))
@click.option("--journal", default="natcompsci", show_default=True)
@click.option("--theme", default="ruhi", show_default=True)
@click.option("--dpi", type=int, default=600, show_default=True)
def main(*, table: Path, output: Path, journal: str, theme: str, dpi: int) -> None:
    """Plot pullback Tikhonov conditioning from TABLE."""
    import matplotlib.pyplot as plt
    from chemparseplot.parse.descriptor import read_benchmark_table
    from chemparseplot.plot.descriptor import plot_pullback_conditioning
    from chemparseplot.plot.provenance import file_sha256, save_with_provenance

    df = read_benchmark_table(table)
    fig = plot_pullback_conditioning(df, journal=journal, theme=theme)
    command = " ".join(["rgpycrumbs", "descriptor", "plt-conditioning", *sys.argv[1:]])
    save_with_provenance(
        fig,
        output,
        {},
        command=command,
        hashes={table.name: file_sha256(table)},
        dpi=dpi,
    )
    plt.close(fig)
    click.echo(output)


if __name__ == "__main__":
    main()
