# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "chemparseplot[plot]",
#   "click",
#   "matplotlib",
#   "numpy",
#   "rgpycrumbs>=1.18.1,<2",
# ]
# [tool.uv.sources]
# chemparseplot = { git = "https://github.com/HaoZeke/chemparseplot", rev = "de01219ee3ac6cb05e947946845baeb03bbf56ac" }
# ///
"""Summarise and plot the report of a spectral instanton rate calculation."""

import json
from pathlib import Path

import click
from chemparseplot.parse.spectral_rate import read_rate_report


def _limiting_part(row):
    """Name and share of the largest part of the error bar of a row."""
    if not row.bar_parts:
        return None, None
    name = max(row.bar_parts, key=row.bar_parts.get)
    return name, row.bar_parts[name]


def _summary(row):
    part, share = _limiting_part(row)
    summary = {
        "temperature_K": float(row.temperature.to("kelvin").magnitude),
        "status": row.status,
        "formula": row.formula,
        "ln_kappa": row.ln_kappa,
        "bar": row.bar,
        "largest_bar_part": part,
        "largest_bar_share": share,
        "forces": row.forces,
        "hessian_vector_products": row.hvps,
        "wall_seconds": float(row.wall.to("second").magnitude),
        "refusal": row.refusal,
    }
    if row.recommended is not None:
        summary["recommended_formula"] = row.recommended.formula
        summary["recommended_ln_kappa"] = row.recommended.ln_kappa
    constants = row.rate_constant
    if constants is not None:
        summary["rate_constant_unit"] = constants.unit
        for name in ("harmonic_tst", "recommended", "plain_instanton"):
            constant = getattr(constants, name)
            if constant is not None:
                summary[f"ln_{name}_rate_constant"] = constant.ln_value
                summary[f"{name}_rate_constant_bar"] = constant.bar
    return summary


@click.command()
@click.argument("report", type=click.Path(exists=True, dir_okay=False, path_type=Path))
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
def main(*, report, plot, journal, columns):
    """Summarise the JSON report REPORT of spectral-instanton.

    Prints one entry for every temperature: the tunnelling factor with its error
    bar, the part of the bar that limits it, the calls of the surface and the
    wall time. A refused temperature has its reason in place of a rate. --plot
    writes the rates, the parts of the error bar and the calls as one figure.
    """
    try:
        data = read_rate_report(report)
        if plot is not None:
            from chemparseplot.plot.journal import save_figure
            from chemparseplot.plot.spectral_rate import plot_rate_figure

            figure, _ = plot_rate_figure(data, journal=journal, columns=columns)
            save_figure(figure, plot)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    rows = data.rows
    summary = {
        "system": data.system,
        "pes": data.pes,
        "strictness": data.strictness,
        "crate_version": data.crate_version,
        "git_sha": data.git_sha,
        "crossover_temperature_K": (
            None
            if data.crossover is None
            else float(data.crossover.to("kelvin").magnitude)
        ),
        "temperatures": len(rows),
        "refused": sum(row.ln_kappa is None for row in rows),
        "forces": sum(row.forces for row in rows),
        "hessian_vector_products": sum(row.hvps for row in rows),
        "wall_seconds": sum(float(row.wall.to("second").magnitude) for row in rows),
        "rows": [_summary(row) for row in rows],
    }
    click.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
