#!/usr/bin/env python3
"""Pack a directory of ``.con`` trajectory files into a ``readcon-db`` corpus.

.. versionadded:: 1.17.0

Example::

    rgpycrumbs descriptor pack-corpus results/paths -o results/corpus/trajectories.db
"""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "click>=8.1",
#   "readcon>=0.17.1",
#   "readcon-db>=0.3.1",
#   "chemparseplot>=1.18.0,<2",
# ]
# ///

from __future__ import annotations

from pathlib import Path

import click

try:
    from rgpycrumbs._aux import warn_on_direct_script_import
except ImportError:  # pragma: no cover
    warn_on_direct_script_import = None

if warn_on_direct_script_import is not None:
    warn_on_direct_script_import(__name__, "rgpycrumbs descriptor pack-corpus")


@click.command()
@click.argument("con_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    required=True,
    type=click.Path(path_type=Path),
    help="Destination readcon-db SQLite corpus path.",
)
@click.option(
    "--pattern",
    default="*.con",
    show_default=True,
    help="Glob pattern for .con files inside CON_DIR.",
)
def main(*, con_dir: Path, output: Path, pattern: str) -> None:
    """Pack .con trajectories from CON_DIR into a readcon-db corpus."""
    from chemparseplot.parse.descriptor import pack_con_directory_to_corpus

    count = pack_con_directory_to_corpus(con_dir, output, pattern=pattern)
    click.echo(f"Packed {count} trajectories into {output}")


if __name__ == "__main__":
    main()
