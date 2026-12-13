"""Compare the cost of finding an instanton and calculating its rate."""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "click",
#   "matplotlib>=3.7",
#   "numpy",
#   "chemparseplot[plot]",
# ]
# [tool.uv.sources]
# chemparseplot = { git = "https://github.com/HaoZeke/chemparseplot", rev = "625702a770d7cc8fc8edaea6e8df65a886ea609f" }
# ///

import csv
from pathlib import Path

import click
from chemparseplot.plot.evaluation_costs import plot_evaluation_costs


@click.command()
@click.argument("attempts", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--plot", required=True, type=click.Path(dir_okay=False, path_type=Path))
def main(attempts, plot):
    """Plot ATTEMPTS, one CSV row per method and temperature attempt.

    Columns are method, temperature_K, outcome (returned_rate or refused),
    search, output and rate. Each count uses the boundary declared for its
    series. Keep Hessian evaluations and cache hits in the supporting data.
    """
    with attempts.open(newline="") as source:
        figure = plot_evaluation_costs(csv.DictReader(source))
    figure.savefig(plot, dpi=300)


if __name__ == "__main__":
    main()
