#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "click",
#   "matplotlib>=3.8.2",
#   "chemparseplot[plot]",
# ]
# [tool.uv.sources]
# chemparseplot = { git = "https://github.com/HaoZeke/chemparseplot", rev = "625702a770d7cc8fc8edaea6e8df65a886ea609f" }
# ///
"""Render measured Landfold cells and their marginal probabilities."""

from pathlib import Path

import click


@click.command()
@click.option(
    "--input",
    "source",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Landfold FES CSV containing x, y, F and optional density.",
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Destination figure, for example grid.svg, grid.pdf or grid.png.",
)
@click.option(
    "--kt",
    type=click.FloatRange(min=0, min_open=True),
    help="Override the grid's thermal scale.",
)
@click.option(
    "--on",
    type=click.Choice(["density", "free-energy"]),
    default="density",
    show_default=True,
)
@click.option(
    "--floor", type=click.FloatRange(0, 1, max_open=True), default=0.0, show_default=True
)
@click.option(
    "--fmax",
    type=click.FloatRange(min=0, min_open=True),
    help="Hide values at or above this cutoff.",
)
@click.option("--title")
@click.option("--xlabel", default=r"$s_1$")
@click.option("--ylabel", default=r"$s_2$")
@click.option("--clabel")
@click.option("--cmap", default="magma", show_default=True)
@click.option("--marginals/--no-marginals", default=True, show_default=True)
@click.option("--dpi", type=click.IntRange(1), default=240, show_default=True)
def main(source, output, kt, **options):
    """Plot observed cells without interpolation. Empty bins remain blank."""
    import matplotlib.pyplot as plt
    from chemparseplot.parse.landfold import load_fes_csv
    from chemparseplot.plot.fes import plot_fes_grid

    if source.resolve() == output.resolve():
        msg = "Choose a figure path distinct from the input grid"
        raise click.BadParameter(msg, param_hint="--output")
    try:
        grid = load_fes_csv(source, kt=kt)
        fig = plot_fes_grid(grid, **options)
        try:
            output.parent.mkdir(exist_ok=True, parents=True)
            fig.savefig(output, dpi=options["dpi"], facecolor=fig.get_facecolor())
        finally:
            plt.close(fig)
    except (OSError, ValueError, FloatingPointError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(str(output))


if __name__ == "__main__":
    main()
