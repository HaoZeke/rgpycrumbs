#!/usr/bin/env python3
"""Draw a QMCPACK energy trace with its blocking error, and the DMC population.

.. versionadded:: 1.15.0

TABLE is ``<project>.sNNN.scalar.dat`` (one row per block) or
``<project>.sNNN.dmc.dat`` (one row per step). ``<prefix>-trace`` shows the
local energy, the ``--equil`` leading rows shaded as discarded, block means,
and beside it the standard error against block size (Flyvbjerg-Petersen
blocking) with the plateau ringed. A ``dmc.dat`` also gives
``<prefix>-population``: walkers and trial energy against step. The mean, its
error and the autocorrelation time are printed::

    rgpycrumbs qmcpack plt-energy qmc.s001.dmc.dat --equil 500 -o figs/qmc
"""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "click>=8.1",
#   "numpy>=1.26",
#   "matplotlib>=3.8.2",
#   "pint>=0.22",
#   "cmcrameri>=1.7",
#   "chemparseplot @ git+https://github.com/HaoZeke/chemparseplot@03ee7c5f198cb775fa8f7f64682a3e32495c0fac",
# ]
# ///

from __future__ import annotations

import sys
from pathlib import Path

import click
from chemparseplot.parse.qmcpack import parse_dmc_dat, parse_scalar_dat, reblock
from chemparseplot.plot.provenance import file_sha256, save_with_provenance
from chemparseplot.plot.qmcpack import plot_energy_trace, plot_population

try:
    from rgpycrumbs._aux import warn_on_direct_script_import
except ImportError:  # pragma: no cover - script copy without the package root
    warn_on_direct_script_import = None

if warn_on_direct_script_import is not None:
    warn_on_direct_script_import(__name__, "rgpycrumbs qmcpack plt-energy")


@click.command()
@click.argument("table", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    "prefix",
    required=True,
    type=click.Path(path_type=Path),
    help="Output prefix; the panel name and format are appended.",
)
@click.option(
    "--equil",
    type=int,
    default=0,
    show_default=True,
    help="Leading rows discarded as equilibration.",
)
@click.option(
    "--min-blocks",
    type=int,
    default=16,
    show_default=True,
    help="Fewest blocks a blocking level may hold.",
)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["png", "pdf", "svg"]),
    default="png",
    show_default=True,
)
@click.option("--dpi", type=int, default=200, show_default=True)
def main(*, table, prefix, equil, min_blocks, fmt, dpi):
    """Draw the energy trace of TABLE."""
    hashes = {table.name: file_sha256(table)}
    is_dmc = table.name.endswith(".dmc.dat")
    try:
        series = (parse_dmc_dat if is_dmc else parse_scalar_dat)(table)
        if not 0 <= equil < len(series):
            raise click.ClickException(
                f"--equil {equil} is outside the {len(series)} rows of {table}"
            )
        result = reblock(series.energy[equil:], min_blocks=min_blocks)
        figs = {
            "trace": plot_energy_trace(
                series.index, series.energy, equil=equil, blocking=result
            )
        }
        if "NumOfWalkers" in series and "TrialEnergy" in series:
            figs["population"] = plot_population(series, equil=equil)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"LocalEnergy {result.mean:.8f} +/- {result.error:.2g} Ha, "
        f"tau_int {result.tau_int:.3g} rows, block {result.block_size}, "
        f"{'plateau' if result.converged else 'no plateau: error is a lower bound'}"
    )
    command = " ".join(["rgpycrumbs", "qmcpack", "plt-energy", *sys.argv[1:]])
    for panel, fig in figs.items():
        out = prefix.with_name(f"{prefix.name}-{panel}.{fmt}")
        save_with_provenance(fig, out, {}, command=command, hashes=hashes, dpi=dpi)
        click.echo(out)


if __name__ == "__main__":
    main()
