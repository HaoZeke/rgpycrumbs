#!/usr/bin/env python3
"""Plot force-informed Hermite NEB energy profiles from a ``readcon-db`` corpus or ``.con`` dir.

.. versionadded:: 1.17.0

Example::

    rgpycrumbs descriptor plt-mep results/corpus/trajectories.db -o figs/fig_mep.pdf \
        --panel "xtb_hcn_soap_lbfgs_arc:xtb_hcn_cartesian_cineb_arc:HCN -> HNC (GFN2-xTB)"
"""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "click>=8.1",
#   "numpy>=1.26",
#   "matplotlib>=3.8.2",
#   "readcon>=0.17.1",
#   "readcon-db>=0.3.1",
#   "chemparseplot>=1.18.0,<2",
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
    warn_on_direct_script_import(__name__, "rgpycrumbs descriptor plt-mep")


def _parse_panel(spec: str, source: Path) -> dict:
    parts = spec.split(":", 2)
    if len(parts) < 2:
        raise click.BadParameter(
            f"Expected 'key:ref_key:Title' (or 'key::Title'), got {spec!r}"
        )
    key = parts[0].strip()
    ref_key = parts[1].strip() if len(parts) >= 2 else ""
    title = parts[2].strip() if len(parts) == 3 else key
    item = {
        "source": source,
        "key": key,
        "title": title,
        "label": "Riemannian SOAP CI-NEB",
    }
    if ref_key:
        item["ref_source"] = source
        item["ref_key"] = ref_key
        item["ref_label"] = "Cartesian CI-NEB"
    return item


@click.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(path_type=Path))
@click.option(
    "--panel",
    "panel_specs",
    multiple=True,
    required=True,
    help="Panel spec 'soap_key:cart_ref_key:Title'.",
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
    """Plot Hermite NEB energy profiles natively from readcon-db or .con directory."""
    import matplotlib.pyplot as plt
    from chemparseplot.plot.descriptor import plot_mep_profile_grid
    from chemparseplot.plot.provenance import file_sha256, save_with_provenance

    panels = [_parse_panel(s, source) for s in panel_specs]
    fig = plot_mep_profile_grid(panels, journal=journal, theme=theme)
    hashes = {source.name: file_sha256(source)} if source.is_file() else {}
    command = " ".join(["rgpycrumbs", "descriptor", "plt-mep", *sys.argv[1:]])
    save_with_provenance(fig, output, {}, command=command, hashes=hashes, dpi=dpi)
    plt.close(fig)
    click.echo(output)


if __name__ == "__main__":
    main()
