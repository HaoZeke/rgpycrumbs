#!/usr/bin/env python3
"""Plot Bochner-Matern pullback LOO accuracy, rgsafemath::dd64 conditioning, and RFF error.

.. versionadded:: 1.17.0

Example::

    rgpycrumbs descriptor plt-spectral bench.csv rff.csv --safemath rgsafemath.csv -o figs/fig_spectral.pdf
"""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "click>=8.1",
#   "numpy>=1.26",
#   "pandas>=2.0",
#   "matplotlib>=3.8.2",
#   "chemparseplot>=1.19.0,<2",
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
    warn_on_direct_script_import(__name__, "rgpycrumbs descriptor plt-spectral")


@click.command()
@click.argument("bench_csv", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("rff_csv", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--safemath",
    "safemath_csv",
    default=None,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Optional rgsafemath::dd64 vs fp64 Cholesky conditioning CSV.",
)
@click.option("-o", "--output", required=True, type=click.Path(path_type=Path))
@click.option("--journal", default="natcompsci", show_default=True)
@click.option("--theme", default="ruhi", show_default=True)
@click.option("--dpi", type=int, default=600, show_default=True)
def main(
    *,
    bench_csv: Path,
    rff_csv: Path,
    safemath_csv: Path | None,
    output: Path,
    journal: str,
    theme: str,
    dpi: int,
) -> None:
    """Plot Bochner-Matern pullback LOO accuracy, rgsafemath conditioning, and RFF error."""
    import matplotlib.pyplot as plt
    from chemparseplot.parse.descriptor import read_benchmark_table
    from chemparseplot.plot.descriptor import plot_spectral_kernel_bench
    from chemparseplot.plot.provenance import file_sha256, save_with_provenance

    bench_df = read_benchmark_table(bench_csv)
    rff_df = read_benchmark_table(rff_csv)
    safemath_df = read_benchmark_table(safemath_csv) if safemath_csv is not None else None
    fig = plot_spectral_kernel_bench(
        bench_df,
        rff_df,
        safemath_df,
        journal=journal,
        theme=theme,
    )
    hashes = {bench_csv.name: file_sha256(bench_csv), rff_csv.name: file_sha256(rff_csv)}
    if safemath_csv is not None:
        hashes[safemath_csv.name] = file_sha256(safemath_csv)
    command = " ".join(["rgpycrumbs", "descriptor", "plt-spectral", *sys.argv[1:]])
    save_with_provenance(fig, output, {}, command=command, hashes=hashes, dpi=dpi)
    plt.close(fig)
    click.echo(output)


if __name__ == "__main__":
    main()
