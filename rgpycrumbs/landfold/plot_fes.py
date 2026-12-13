#!/usr/bin/env -S uv run --script
"""Draw a landfold FES CSV through the NEB GP landscape stack.

Landfold writes ``# x y F rho`` via ``landfold fes --csv``. This script
does not invert the histogram. It loads that grid and calls
``chemparseplot.plot.landfold.plot_fes``, which fits
``rgpycrumbs.surfaces`` (default ``grad_imq``) the same way
``rgpycrumbs eon plt-neb`` draws a reaction landscape.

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
    warn_on_direct_script_import(__name__, "rgpycrumbs landfold plot-fes")


@click.command()
@click.option(
    "--input",
    "inp",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="CSV from `landfold fes --csv` (columns x y F rho).",
)
@click.option(
    "--output",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output figure path (.png or .svg).",
)
@click.option(
    "--kt",
    type=click.FloatRange(min=0, min_open=True),
    help="Override the thermal scale. Defaults to the grid header or 1 for legacy grids.",
)
@click.option(
    "--on",
    type=click.Choice(["density", "free-energy"]),
    default="density",
    show_default=True,
    help="Fit unclipped -kT ln(rho/rhomax) or landfold's F grid.",
)
@click.option(
    "--floor",
    default=0.006,
    show_default=True,
    type=click.FloatRange(0, 1, max_open=True),
)
@click.option("--fmax", default=None, type=float, help="Drop z >= fmax from the fit set.")
@click.option("--clabel", default=None, help="Colorbar label (default F/kT when kt=1).")
@click.option("--xlabel", default=r"$s_1$", show_default=True)
@click.option("--ylabel", default=r"$s_2$", show_default=True)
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
    help="IMQ/Matern length hint. Default is 0.1 of the (s1,s2) span.",
)
@click.option(
    "--show-pts/--hide-pts", default=False, help="Draw all retained observations."
)
def main(
    inp,
    output,
    kt,
    on,
    floor,
    fmax,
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
    from chemparseplot.parse.landfold import load_fes_csv
    from chemparseplot.plot.landfold import plot_fes
    from chemparseplot.plot.neb import SurfaceFitConfig

    try:
        fes = load_fes_csv(inp, kt=kt)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--input") from exc
    fig = plot_fes(
        fes,
        xlabel=xlabel,
        ylabel=ylabel,
        clabel=clabel,
        on=on,
        floor=floor,
        fmax=fmax,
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
