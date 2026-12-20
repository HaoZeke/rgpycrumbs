#!/usr/bin/env python3
"""Plot vector molecular bonding atlas from a ``readcon-db`` corpus or ``.con`` directory.

.. versionadded:: 1.17.0

Example::

    rgpycrumbs descriptor plt-atlas results/corpus/trajectories.db -o figs/fig_atlas.pdf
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
    warn_on_direct_script_import(__name__, "rgpycrumbs descriptor plt-atlas")

_DEFAULT_BANDS = (
    "claisen_uma__soap_metric_cineb:Claisen [3,3] (UMA-S-1.1):60",
    "diels_alder_uma__soap_metric_cineb:Diels-Alder [4+2] (UMA-S-1.1):75",
    "cope_uma__soap_metric_cineb:Cope [3,3] (UMA-S-1.1):75",
    "sn2_uma__soap_metric_cineb:SN2 F- + CH3Cl (UMA-S-1.1):85",
)


def _parse_band(spec: str, source: Path) -> dict:
    key, sep, rest = spec.partition(":")
    if not sep or not key or not rest:
        raise click.BadParameter(f"Expected 'key:Title[:elev]', got {spec!r}")
    title, elev = rest, 65.0
    head, sep2, tail = rest.rpartition(":")
    if sep2 and tail:
        try:
            elev = float(tail)
        except ValueError:
            title = rest
        else:
            title = head
    return {"key": key, "title": title, "elev": elev, "source": source}


@click.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(path_type=Path))
@click.option(
    "--band",
    "band_specs",
    multiple=True,
    help="Band spec 'corpus_key:Title[:elev_deg]'.",
)
@click.option("--journal", default="natcompsci", show_default=True)
@click.option("--theme", default="ruhi", show_default=True)
@click.option("--dpi", type=int, default=600, show_default=True)
def main(
    *,
    source: Path,
    output: Path,
    band_specs: tuple[str, ...],
    journal: str,
    theme: str,
    dpi: int,
) -> None:
    """Plot molecular bonding atlas natively from readcon-db or .con dir."""
    import matplotlib.pyplot as plt
    from chemparseplot.plot.descriptor import plot_reaction_bonding_atlas
    from chemparseplot.plot.provenance import file_sha256, save_with_provenance

    specs = band_specs or _DEFAULT_BANDS
    bands = [_parse_band(s, source) for s in specs]
    fig = plot_reaction_bonding_atlas(bands, journal=journal, theme=theme)
    hashes = {source.name: file_sha256(source)} if source.is_file() else {}
    command = " ".join(["rgpycrumbs", "descriptor", "plt-atlas", *sys.argv[1:]])
    save_with_provenance(fig, output, {}, command=command, hashes=hashes, dpi=dpi)
    plt.close(fig)
    click.echo(output)


if __name__ == "__main__":
    main()
