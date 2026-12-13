#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["click>=8.1", "pandas", "numpy", "matplotlib>=3.8.2", "chemparseplot[plot]"]
# [tool.uv.sources]
# chemparseplot = { git = "https://github.com/HaoZeke/chemparseplot", rev = "b839186e83089bafcf8f989d92eccaf7107992bb" }
# ///
"""Plot a direct sum of axis-aligned PLUMED Gaussian hills."""

from dataclasses import replace
from pathlib import Path

import click
from chemparseplot.parse.plumed import calculate_fes_from_hills, find_fes_minima


def _bounds(pair):
    import math

    if pair is not None and (not all(map(math.isfinite, pair)) or pair[0] >= pair[1]):
        raise click.BadParameter("periodic bounds must be finite and increasing")
    return pair


@click.command()
@click.argument("hills", type=click.Path(path_type=Path, dir_okay=False), default="HILLS")
@click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path, dir_okay=False),
    default="fes_plot_with_minima.png",
    show_default=True,
)
@click.option(
    "--points",
    type=click.IntRange(min=16),
    default=128,
    show_default=True,
    help="Grid width. Use a multiple of eight to label minima.",
)
@click.option("--max-hills", type=click.IntRange(min=1), help="Use the first N hills.")
@click.option("--period-x", nargs=2, type=float, help="Periodic bounds of the first CV.")
@click.option("--period-y", nargs=2, type=float, help="Periodic bounds of the second CV.")
@click.option("--xlabel", default="Collective variable 1", help="First CV and its unit.")
@click.option("--ylabel", default="Collective variable 2", help="Second CV and its unit.")
@click.option(
    "--unit", default="kJ/mol", show_default=True, help="Unit of the hill heights."
)
@click.option("--minima/--no-minima", default=True, show_default=True)
def main(
    hills, output, points, max_hills, period_x, period_y, xlabel, ylabel, unit, minima
):
    """Draw the negative Gaussian bias from a one- or two-dimensional HILLS file.

    Supply time, one or two CVs, their widths, height and bias factor in
    that order. Heights are summed as stored. The lowest grid value sets
    the zero of energy. Supply explicit bounds for periodic coordinates.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from chemparseplot.plot.plumed import plot_fes_1d, plot_fes_2d

    if minima and points % 8:
        raise click.BadParameter(
            "use a multiple of eight or --no-minima", param_hint="--points"
        )
    if hills.resolve() == output.resolve():
        raise click.BadParameter(
            "choose a different path from HILLS", param_hint="--output"
        )
    if output.suffix.lower() not in {".pdf", ".png", ".svg"}:
        raise click.BadParameter("choose .png, .svg or .pdf", param_hint="--output")
    _bounds(period_x)
    _bounds(period_y)
    try:
        table = np.loadtxt(hills, ndmin=2)
        if table.shape[1] not in {5, 7}:
            raise click.ClickException("expected five (1D) or seven (2D) columns")
        dim = (table.shape[1] - 3) // 2
        if dim == 1 and period_y:
            raise click.BadParameter("requires 2D hills", param_hint="--period-y")
        data = {
            "hillsfile": table,
            "pcv1": period_x,
            "pcv2": period_y,
            "per": [p is not None for p in (period_x, period_y)[:dim]],
        }
        raw = calculate_fes_from_hills(data, imax=max_hills, npoints=points)
        result = replace(raw, fes=raw.fes - raw.fes.min())
        wells = find_fes_minima(result) if minima else None
        if wells is not None:
            click.echo(wells.minima.to_string(index=False))
        if dim == 1:
            fig = plot_fes_1d(result, wells, xlabel=xlabel, unit=unit)
        else:
            fig = plot_fes_2d(result, wells, xlabel=xlabel, ylabel=ylabel, unit=unit)
        try:
            fig.savefig(output, dpi=300, bbox_inches="tight")
        finally:
            plt.close(fig)
    except (OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    used = min(len(table), max_hills or len(table))
    click.echo(f"{used} hills, {dim}D, {points} points per axis. Saved {output}")


if __name__ == "__main__":
    main()
