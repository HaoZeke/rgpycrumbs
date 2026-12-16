#!/usr/bin/env python3
"""Plot Dolan-More performance profiles and convergence acceptance curves.

.. versionadded:: 1.17.0

Example::

    rgpycrumbs descriptor plt-profiles mlip_neb.csv mlip_ocineb.csv -o figs/fig_profiles.pdf
"""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "click>=8.1",
#   "numpy>=1.26",
#   "pandas>=2.0",
#   "matplotlib>=3.8.2",
#   "chemparseplot>=1.17.0,<2",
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
    warn_on_direct_script_import(__name__, "rgpycrumbs descriptor plt-profiles")


@click.command()
@click.argument(
    "tables",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option("-o", "--output", required=True, type=click.Path(path_type=Path))
@click.option("--journal", default="natcompsci", show_default=True)
@click.option("--theme", default="ruhi", show_default=True)
@click.option("--dpi", type=int, default=600, show_default=True)
def main(
    *, tables: tuple[Path, ...], output: Path, journal: str, theme: str, dpi: int
) -> None:
    """Plot Dolan-More performance profiles from one or more TABLES."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from chemparseplot.parse.descriptor import read_benchmark_table
    from chemparseplot.plot.descriptor import plot_performance_profiles
    from chemparseplot.plot.provenance import file_sha256, save_with_provenance

    df = pd.concat([read_benchmark_table(t) for t in tables], ignore_index=True)
    fig = plot_performance_profiles(df, journal=journal, theme=theme)
    command = " ".join(["rgpycrumbs", "descriptor", "plt-profiles", *sys.argv[1:]])
    save_with_provenance(
        fig,
        output,
        {},
        command=command,
        hashes={t.name: file_sha256(t) for t in tables},
        dpi=dpi,
    )
    plt.close(fig)
    click.echo(output)


if __name__ == "__main__":
    main()
