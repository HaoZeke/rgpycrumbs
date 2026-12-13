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
# [tool.uv.sources]
# chemparseplot = { git = "https://github.com/HaoZeke/chemparseplot", rev = "344bc5af23d7001b2d4e3b771d9b8d5ee9b6f9b0" }
# rgpycrumbs = { git = "https://github.com/HaoZeke/rgpycrumbs", rev = "a174efea389ba2da19d0c100f9fa076b46f380a5" }
# ///

from __future__ import annotations

from pathlib import Path

import click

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
@click.option(
    "--method",
    type=click.Choice(
        [
            "grad_imq",
            "grad_imq_ny",
            "grad_matern",
            "grad_rq",
            "grad_se",
            "imq",
            "matern",
            "tps",
            "rbf",
            "idw",
        ]
    ),
    default="grad_imq",
    show_default=True,
    help="rgpycrumbs.surfaces model (grad_imq matches eOn NEB TOML).",
)
@click.option(
    "--support-radius",
    type=click.FloatRange(min=0, min_open=True),
    help="Fade the fit beyond this distance from a measured point (plane units).",
)
@click.option("--auto-thin/--no-auto-thin", default=True, show_default=True)
@click.option(
    "--max-surface-points", default=300, show_default=True, type=click.IntRange(2)
)
@click.option("--n-inducing", default=None, type=click.IntRange(1))
@click.option(
    "--rbf-smooth",
    default=None,
    type=float,
    help="IMQ/Matern length hint. Default is 0.1 of the plane span.",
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
    show_pts,
) -> None:
    from chemparseplot.parse.representation import from_path_forces, load_energy_table
    from chemparseplot.plot.neb import SurfaceFitConfig
    from chemparseplot.plot.representation import plot_energy

    try:
        rep = load_energy_table(inp, frame=frame)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--input") from exc
    if rep.f_para is not None and (rep.grad_x is None or rep.grad_y is None):
        rep = from_path_forces(
            rep.x,
            rep.y,
            rep.energy,
            rep.f_para,
            frame=frame,
            step=rep.step,
        )
    fig = plot_energy(
        rep,
        project_path=project_path,
        xlabel=xlabel,
        ylabel=ylabel,
        clabel=clabel,
        method=method,
        support_radius=support_radius,
        surface_fit=SurfaceFitConfig(
            auto_thin=auto_thin, max_surface_points=max_surface_points
        ),
        n_inducing=n_inducing,
        rbf_smooth=rbf_smooth,
        show_pts=show_pts,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    from matplotlib import pyplot as plt

    try:
        fig.savefig(output, dpi=170, facecolor="white", bbox_inches="tight")
    finally:
        plt.close(fig)
    click.echo(str(output))


if __name__ == "__main__":
    main()
