#!/usr/bin/env python3
"""Plot gradient-Matern (s, d) reaction landscapes + structure strips from ``readcon-db`` / ``.con``.

.. versionadded:: 1.17.0

Example::

    rgpycrumbs descriptor plt-landscape results/corpus/trajectories.db -o figs/fig_landscape.pdf \
        --panel "uma_17_claisen_soap_lbfgs_idpp:uma_17_claisen_cartesian_cineb_idpp:uma_17_claisen_riemannian_soap_ocineb_idpp:Claisen [3,3] (UMA-S-1.1)"
"""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "ase>=3.22",
#   "click>=8.1",
#   "numpy>=1.26",
#   "matplotlib>=3.8.2",
#   "readcon>=0.17.1",
#   "readcon-db>=0.3.1",
#   "chemparseplot>=1.19.0,<2",
# ]
# ///

from __future__ import annotations

import sys
from pathlib import Path

import click

try:
    from rgpycrumbs._aux import warn_on_direct_script_import
except ImportError:  # pragma: no cover
    warn_on_direct_script_import = None

if warn_on_direct_script_import is not None:
    warn_on_direct_script_import(__name__, "rgpycrumbs descriptor plt-landscape")

_DEFAULT_PANELS = (
    "uma_17_claisen_soap_lbfgs_idpp:uma_17_claisen_cartesian_cineb_idpp:uma_17_claisen_riemannian_soap_ocineb_idpp:Claisen [3,3] (UMA-S-1.1)",
    "uma_09_parentdielsalder_soap_lbfgs_idpp:uma_09_parentdielsalder_cartesian_cineb_idpp:uma_09_parentdielsalder_riemannian_soap_ocineb_idpp:Diels-Alder [4+2] (UMA-S-1.1)",
)


def _parse_panel(spec: str, source: Path) -> dict:
    parts = spec.split(":", 3)
    if len(parts) != 4 or not all(parts[i].strip() for i in (0, 1, 3)):
        raise click.BadParameter(
            f"Expected 'soap_key:cart_key:[oci_key]:Title', got {spec!r}"
        )
    soap_key, cart_key, oci_key = (p.strip() for p in parts[:3])
    title = parts[3].strip()
    return {
        "source": source,
        "soap_key": soap_key,
        "cart_key": cart_key,
        "oci_key": oci_key or None,
        "title": title,
    }


@click.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(path_type=Path))
@click.option(
    "--panel",
    "panel_specs",
    multiple=True,
    help="Panel spec 'soap_key:cart_key:oci_key:Title'.",
)
@click.option("--journal", default="natcompsci", show_default=True)
@click.option("--theme", default="ruhi", show_default=True)
@click.option("--dpi", type=int, default=600, show_default=True)
def main(
    *,
    source: Path,
    output: Path,
    panel_specs: tuple[str, ...],
    journal: str,
    theme: str,
    dpi: int,
) -> None:
    """Plot dual (s, d) reaction landscapes natively from readcon-db or .con dir."""
    import matplotlib.pyplot as plt
    from chemparseplot.plot.descriptor import plot_dual_reaction_landscape
    from chemparseplot.plot.provenance import file_sha256, save_with_provenance

    specs = panel_specs or _DEFAULT_PANELS
    panels = [_parse_panel(s, source) for s in specs]
    fig = plot_dual_reaction_landscape(panels, journal=journal, theme=theme)
    hashes = {source.name: file_sha256(source)} if source.is_file() else {}
    command = " ".join(["rgpycrumbs", "descriptor", "plt-landscape", *sys.argv[1:]])
    save_with_provenance(fig, output, {}, command=command, hashes=hashes, dpi=dpi)
    plt.close(fig)
    click.echo(output)


if __name__ == "__main__":
    main()
