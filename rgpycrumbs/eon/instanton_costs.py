"""Compare the cost of finding an instanton and calculating its rate."""

# /// script
# requires-python = ">=3.11"
# dependencies = ["click", "matplotlib>=3.7", "numpy", "chemparseplot @ git+https://github.com/HaoZeke/chemparseplot@fd55cd21d2a932feb6ebc274c78234ea1d9f6157"]
# ///

import csv
from pathlib import Path

import click


@click.command()
@click.argument("attempts", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--plot", required=True, type=click.Path(dir_okay=False, path_type=Path))
def main(attempts, plot):
    """Plot ATTEMPTS, one CSV row per method and temperature attempt.

    Columns are method, temperature_K, outcome (returned_rate or refused),
    search, output and rate. Each count uses the boundary declared for its
    series. Keep Hessian evaluations and cache hits in the supporting data.
    """
    from chemparseplot.plot.evaluation_costs import plot_evaluation_costs

    with attempts.open(newline="") as source:
        figure = plot_evaluation_costs(csv.DictReader(source))
    figure.savefig(plot, dpi=300)


if __name__ == "__main__":
    main()
