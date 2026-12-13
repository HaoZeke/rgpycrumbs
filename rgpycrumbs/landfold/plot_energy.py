#!/usr/bin/env -S uv run --script
"""Draw potential energy on a metric 2D plane (MethodsX).

Reads ``# x y energy [f_para] [step]`` (``chemparseplot.energy.v1``)
and calls ``chemparseplot.plot.representation.plot_energy``. Occupancy
FES CSVs are not this field.

"""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "click",
#   "matplotlib",
#   "numpy",
#   "jax",
#   "scipy>=1.11",
#   "chemparseplot[neb,plot]",
#   "rgpycrumbs",
# ]
# [tool.uv.sources.chemparseplot]
# git = "https://github.com/HaoZeke/chemparseplot"
# rev = "4a4bad30757657a4b7c044bd84f2cabcb07a5558"
# [tool.uv.sources.rgpycrumbs]
# git = "https://github.com/HaoZeke/rgpycrumbs"
# rev = "15a5c20d35019d2b95d99753af888660e7161b1d"
# ///

from __future__ import annotations

import os
from pathlib import Path

import click
import numpy as np

from rgpycrumbs.landfold._fit import fit_options
from rgpycrumbs.landfold._fit import fit_report as summarize_fit

try:
    from rgpycrumbs._aux import warn_on_direct_script_import
except ImportError:  # pragma: no cover
    warn_on_direct_script_import = None

if warn_on_direct_script_import is not None:
    warn_on_direct_script_import(__name__, "rgpycrumbs landfold plot-energy")


@click.command()
@click.option(
    "--input",
    "inp",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Energy table: x y energy [f_para] [step].",
)
@click.option(
    "--output",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output figure path (.png or .svg).",
)
@click.option(
    "--frame",
    type=click.Choice(["plane", "rmsd", "progress", "landfold"]),
    default="rmsd",
    show_default=True,
    help="rmsd rotates (r,p) to (s,d). landfold keeps (s1,s2).",
)
@click.option(
    "--project-path/--no-project-path",
    default=None,
    help="Override frame default for the (s,d) rotation.",
)
@click.option("--clabel", default=r"$E$", show_default=True)
@click.option("--xlabel", default=None)
@click.option("--ylabel", default=None)
@fit_options
@click.option(
    "--path-length",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Cumulative physical length, one value per row. Requires parallel forces.",
)
@click.option("--show-pts/--hide-pts", default=True, show_default=True)
def main(
    inp,
    output,
    frame,
    project_path,
    clabel,
    xlabel,
    ylabel,
    method,
    support_radius,
    auto_thin,
    max_surface_points,
    n_inducing,
    rbf_smooth,
    optimize,
    smoothing,
    fit_report: bool,
    path_length,
    show_pts,
) -> None:
    # Preserve lightweight command discovery in installations without plotting extras.
    import matplotlib.pyplot as plt
    from chemparseplot.parse.representation import from_path_forces, load_energy_table
    from chemparseplot.plot.neb import SurfaceFitConfig
    from chemparseplot.plot.representation import plot_energy

    try:
        rep = load_energy_table(inp, frame=frame)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--input") from exc
    if path_length is not None:
        if rep.f_para is None or not method.startswith("grad_"):
            msg = "supply parallel forces in the input and select a gradient kernel"
            raise click.BadParameter(msg, param_hint="--path-length")
        try:
            distance = np.loadtxt(path_length, ndmin=2)
            if distance.shape != (len(rep.x), 1):
                msg = "expected one cumulative distance per image"
                raise ValueError(msg)
            rep = from_path_forces(
                rep.x,
                rep.y,
                rep.energy,
                rep.f_para,
                frame=frame,
                step=rep.step,
                smooth=False,
                path_length=distance[:, 0],
            )
        except (OSError, ValueError) as exc:
            raise click.BadParameter(str(exc), param_hint="--path-length") from exc
    result = plot_energy(
        rep,
        project_path=project_path,
        xlabel=xlabel,
        ylabel=ylabel,
        clabel=clabel,
        method=method,
        support_radius=support_radius,
        surface_fit=SurfaceFitConfig(
            auto_thin=auto_thin,
            max_surface_points=max_surface_points,
            optimize=optimize,
            smoothing=smoothing,
        ),
        n_inducing=n_inducing,
        rbf_smooth=rbf_smooth,
        show_pts=show_pts,
        return_surface=fit_report,
    )
    fig = result[0] if fit_report else result
    try:
        report = summarize_fit(output, result[1]) if fit_report else str(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=170, facecolor="white", bbox_inches="tight")
    finally:
        plt.close(fig)
    click.echo(report)


if __name__ == "__main__":
    # Preserve double-precision coordinates in the isolated plotting process.
    os.environ.setdefault("JAX_ENABLE_X64", "True")
    main()
