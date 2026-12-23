#!/usr/bin/env python3
"""Plot the 4-tier transition-state search cost ladder + sparse SOAP scaling.

.. versionadded:: 1.17.0

Example::

    rgpycrumbs descriptor plt-ladder neb.csv ocineb.csv gpridge.csv sparse.csv -o figs/fig_ladder.pdf
"""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "click>=8.1",
#   "numpy>=1.26",
#   "pandas>=2.0",
#   "matplotlib>=3.8.2",
#   "chemparseplot>=1.20.0,<2",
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
    warn_on_direct_script_import(__name__, "rgpycrumbs descriptor plt-ladder")


@click.command()
@click.argument("neb_csv", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument(
    "ocineb_csv", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.argument(
    "gpridge_csv", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.argument(
    "sparse_csv", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "--descriptors-csv",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional paired vanilla GPRidge vs GPRidge+rgdesc SOAP CSV.",
)
@click.option("-o", "--output", required=True, type=click.Path(path_type=Path))
@click.option("--journal", default="natcompsci", show_default=True)
@click.option("--theme", default="ruhi", show_default=True)
@click.option("--dpi", type=int, default=600, show_default=True)
def main(
    *,
    neb_csv: Path,
    ocineb_csv: Path,
    gpridge_csv: Path,
    sparse_csv: Path,
    descriptors_csv: Path | None,
    output: Path,
    journal: str,
    theme: str,
    dpi: int,
) -> None:
    """Plot transition-state search cost ladder + paired GPRidge SOAP + sparse SOAP scaling."""
    import matplotlib.pyplot as plt
    from chemparseplot.parse.descriptor import read_benchmark_table
    from chemparseplot.plot.descriptor import plot_method_ladder
    from chemparseplot.plot.provenance import file_sha256, save_with_provenance

    desc_df = (
        read_benchmark_table(descriptors_csv) if descriptors_csv is not None else None
    )
    fig = plot_method_ladder(
        read_benchmark_table(neb_csv),
        read_benchmark_table(ocineb_csv),
        read_benchmark_table(gpridge_csv),
        read_benchmark_table(sparse_csv),
        desc_df,
        journal=journal,
        theme=theme,
    )
    hash_paths = [neb_csv, ocineb_csv, gpridge_csv, sparse_csv]
    if descriptors_csv is not None:
        hash_paths.append(descriptors_csv)
    hashes = {p.name: file_sha256(p) for p in hash_paths}
    command = " ".join(["rgpycrumbs", "descriptor", "plt-ladder", *sys.argv[1:]])
    save_with_provenance(fig, output, {}, command=command, hashes=hashes, dpi=dpi)
    plt.close(fig)
    click.echo(output)


if __name__ == "__main__":
    main()
