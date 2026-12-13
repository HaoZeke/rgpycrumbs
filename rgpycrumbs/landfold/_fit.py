"""Shared options and residual reporting for Landfold surface commands."""

import json
import math

import click
import numpy as np


def _finite(ctx, param, value):
    if value is not None and not math.isfinite(value):
        raise click.BadParameter("must be finite", ctx, param)
    return value


def fit_options(command):
    """Expose the same kernel controls for energy and occupancy surfaces."""
    options = [
        click.option(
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
            help="Surface model. IDW uses inverse-square distance weights.",
        ),
        click.option(
            "--support-radius",
            type=click.FloatRange(min=0, min_open=True),
            callback=_finite,
            help="Fade beyond this distance from a measured point (plane units).",
        ),
        click.option("--auto-thin/--no-auto-thin", default=True, show_default=True),
        click.option(
            "--max-surface-points", default=300, show_default=True, type=click.IntRange(2)
        ),
        click.option("--n-inducing", default=None, type=click.IntRange(1)),
        click.option(
            "--rbf-smooth",
            type=click.FloatRange(min=0, min_open=True),
            callback=_finite,
            help="IMQ or Matérn length in plane units. Default is 0.1 of the span.",
        ),
        click.option(
            "--optimize/--no-optimize",
            default=True,
            help="Optimize kernel parameters or hold length and smoothing fixed.",
        ),
        click.option(
            "--smoothing",
            type=click.FloatRange(min=0),
            callback=_finite,
            default=0.01,
            show_default=True,
            help="Smoothing variance. Zero requests the model's numerical floor.",
        ),
        click.option(
            "--fit-report",
            is_flag=True,
            help="Print JSON residual statistics at all retained sites, in field units.",
        ),
    ]
    for option in reversed(options):
        command = option(command)
    return command


def fit_report(output, surface):
    """Summarize in-sample agreement, including sites left out by thinning."""
    values = np.abs(surface.residuals)
    if not values.size or not np.isfinite(values).all():
        msg = "The fitted model has no finite residual at one or more measured sites"
        raise click.ClickException(msg)
    return json.dumps(
        {
            "figure": str(output),
            "method": surface.method,
            "observations": int(values.size),
            "mean_absolute_residual": float(values.mean()),
            "maximum_absolute_residual": float(values.max()),
        },
        allow_nan=False,
    )
