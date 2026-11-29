#!/usr/bin/env python3
"""Draw a DMC time-step extrapolation from energies and a supplied fit.

.. versionadded:: 1.15.0

TABLE is JSON with ``tau`` (time steps in 1/Ha), ``energy`` and
``energy_err`` (Ha), and optionally ``fit``, an object of ``tau``, ``mean``
and ``std`` arrays on a grid, and ``next_tau``, the time steps proposed for
the next runs. The command fits nothing: the line and its band of one
standard deviation are the arrays of ``fit``. ``--next TAU`` adds proposed
points. The figure is ``<prefix>-timestep``::

    rgpycrumbs qmcpack plt-timestep extrap.json --next 0.0025 -o figs/h2o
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

import json
import sys
from pathlib import Path

import click
from chemparseplot.plot.provenance import file_sha256, save_with_provenance
from chemparseplot.plot.qmcpack import plot_timestep_extrapolation

try:
    from rgpycrumbs._aux import warn_on_direct_script_import
except ImportError:  # pragma: no cover - script copy without the package root
    warn_on_direct_script_import = None

if warn_on_direct_script_import is not None:
    warn_on_direct_script_import(__name__, "rgpycrumbs qmcpack plt-timestep")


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
    "--next",
    "extra",
    multiple=True,
    type=float,
    help="Proposed time step, added to next_tau of TABLE (repeatable).",
)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["png", "pdf", "svg"]),
    default="png",
    show_default=True,
)
@click.option("--dpi", type=int, default=200, show_default=True)
def main(*, table, prefix, extra, fmt, dpi):
    """Draw the time-step extrapolation of TABLE."""
    hashes = {table.name: file_sha256(table)}
    try:
        raw = json.loads(table.read_text())
        fit = raw.get("fit") or {}
        figs = {
            "timestep": plot_timestep_extrapolation(
                raw["tau"],
                raw["energy"],
                raw["energy_err"],
                fit_tau=fit.get("tau"),
                fit_mean=fit.get("mean"),
                fit_std=fit.get("std"),
                next_tau=[*raw.get("next_tau", []), *extra],
            )
        }
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise click.ClickException(
            'TABLE must be {"tau": [...], "energy": [...], "energy_err": [...]} '
            'with optional "fit": {"tau", "mean", "std"} and "next_tau"'
        ) from exc
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    command = " ".join(["rgpycrumbs", "qmcpack", "plt-timestep", *sys.argv[1:]])
    for panel, fig in figs.items():
        out = prefix.with_name(f"{prefix.name}-{panel}.{fmt}")
        save_with_provenance(fig, out, {}, command=command, hashes=hashes, dpi=dpi)
        click.echo(out)


if __name__ == "__main__":
    main()
