# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "chemparseplot[neb,plot]",
#   "click",
#   "matplotlib",
#   "numpy",
#   "rgpycrumbs>=1.18.1,<2",
# ]
# [tool.uv.sources]
# chemparseplot = { git = "https://github.com/HaoZeke/chemparseplot", rev = "de01219ee3ac6cb05e947946845baeb03bbf56ac" }
# ///
"""List and plot the orbits that spectral-instanton keeps in a readcon-db corpus."""

import json
from pathlib import Path

import click
from chemparseplot.parse.spectral_instanton import read_orbit_corpus


def _row(stored):
    """The row of the stored report at the temperature of the orbit, or None."""
    if stored.report is None:
        return None
    kelvin = stored.orbit.temperature.to("kelvin").magnitude
    for row in stored.report.rows:
        if row.temperature.to("kelvin").magnitude == kelvin:
            return row
    return None


def _summary(stored):
    orbit = stored.orbit
    row = _row(stored)
    return {
        "trajectory": stored.trajectory,
        "source": stored.source,
        "temperature_K": float(orbit.temperature.to("kelvin").magnitude),
        "converged": orbit.converged,
        "nodes": orbit.nodes,
        "missing_nodes": len(orbit.missing),
        "cosines": orbit.cosines,
        "residual": None if orbit.residual is None else orbit.residual.value,
        "status": None if row is None else row.status,
        "ln_kappa": None if row is None else row.ln_kappa,
        "bar": None if row is None else row.bar,
        "git_sha": None if stored.report is None else stored.report.git_sha,
    }


@click.command()
@click.argument("corpus", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--trajectory",
    "trajectories",
    type=int,
    multiple=True,
    help="Keep this trajectory. May repeat.",
)
@click.option(
    "--plot", type=click.Path(dir_okay=False, path_type=Path), help="Write a figure."
)
@click.option(
    "--journal", default="acs", show_default=True, help="Journal format of the figure."
)
@click.option(
    "--columns",
    type=click.Choice(["single", "double"]),
    default="double",
    show_default=True,
    help="Width of the figure in columns of the journal.",
)
def main(*, corpus, trajectories, plot, journal, columns):
    """List the orbits in the readcon-db corpus CORPUS of spectral-instanton.

    Prints one entry for every orbit: its trajectory, its temperature, its grid
    and whether it converged. Where the solver stored the report of the
    temperature, the entry has the tunnelling factor with its error bar.
    --trajectory keeps the named trajectories. --plot writes the energy along
    the orbits, the rates and the parts of the error bar as one figure.
    """
    try:
        orbits = read_orbit_corpus(corpus)
        if trajectories:
            absent = sorted(set(trajectories) - {stored.trajectory for stored in orbits})
            if absent:
                names = ", ".join(map(str, absent))
                msg = f"{corpus} has no orbit in trajectory {names}"
                raise ValueError(msg)
            orbits = tuple(s for s in orbits if s.trajectory in trajectories)
        if plot is not None:
            from chemparseplot.plot.journal import save_figure
            from chemparseplot.plot.spectral_instanton import plot_orbit_corpus_figure

            figure, _ = plot_orbit_corpus_figure(orbits, journal=journal, columns=columns)
            save_figure(figure, plot)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    summary = {"corpus": str(corpus), "orbits": [_summary(stored) for stored in orbits]}
    click.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
