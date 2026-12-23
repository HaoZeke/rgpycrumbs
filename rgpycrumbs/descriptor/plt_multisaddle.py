#!/usr/bin/env python3
"""Plot multi-saddle Lanczos discovery and Sylvester Morse-index conditioning.

.. versionadded:: 1.17.0

Example::

    rgpycrumbs descriptor plt-multisaddle multisaddle.csv sylvester.csv -o figs/fig_ms.pdf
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
    warn_on_direct_script_import(__name__, "rgpycrumbs descriptor plt-multisaddle")


@click.command()
@click.argument(
    "multisaddle_csv", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.argument(
    "sylvester_csv", type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option("-o", "--output", required=True, type=click.Path(path_type=Path))
@click.option("--journal", default="natcompsci", show_default=True)
@click.option("--theme", default="ruhi", show_default=True)
@click.option("--dpi", type=int, default=600, show_default=True)
def main(
    *,
    multisaddle_csv: Path,
    sylvester_csv: Path,
    output: Path,
    journal: str,
    theme: str,
    dpi: int,
) -> None:
    """Plot multi-saddle Lanczos discovery and Sylvester conditioning."""
    import matplotlib.pyplot as plt
    from chemparseplot.parse.descriptor import read_benchmark_table
    from chemparseplot.plot.descriptor import plot_multisaddle_discovery
    from chemparseplot.plot.provenance import file_sha256, save_with_provenance

    fig = plot_multisaddle_discovery(
        read_benchmark_table(multisaddle_csv),
        read_benchmark_table(sylvester_csv),
        journal=journal,
        theme=theme,
    )
    hashes = {
        multisaddle_csv.name: file_sha256(multisaddle_csv),
        sylvester_csv.name: file_sha256(sylvester_csv),
    }
    command = " ".join(["rgpycrumbs", "descriptor", "plt-multisaddle", *sys.argv[1:]])
    save_with_provenance(fig, output, {}, command=command, hashes=hashes, dpi=dpi)
    plt.close(fig)
    click.echo(output)


if __name__ == "__main__":
    main()
