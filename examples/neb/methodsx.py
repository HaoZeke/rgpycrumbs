#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "ase", "numpy", "polars", "readcon", "readcon-db", "readcon-ops",
#   "chemparseplot[neb,plot]>=1.20.0,<2", "rgpycrumbs>=1.18.1,<2", "jax", "httpx", "pillow",
# ]
# [tool.uv.sources]
# readcon-ops = { git = "https://github.com/lode-org/readcon-ops", rev = "d05ab65b4f15b5fe0019cb684e060a3c3e60b948" }
# ///
"""Plot three archived paths from R. Goswami, MethodsX (2026).

See doi:10.1016/j.mex.2026.103851 and the accompanying CC BY 4.0
record doi:10.24435/materialscloud:6r-3y for nebviz_results.tar.xz.
The comparison XYZ files come from the corresponding nebviz_repro tree.
Each map uses every saved band and the last numbered image sequence.
"""

import argparse
import hashlib
import json
import os
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "True")
os.environ.setdefault("MPLBACKEND", "Agg")

import httpx
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read
from chemparseplot.parse.eon.legacy_band import read_legacy_neb_history
from chemparseplot.parse.eon.neb import estimate_rbf_smoothing
from chemparseplot.parse.eon.neb_history import (
    history_to_landscape_df,
    native_rmsd,
    read_neb_history,
    write_neb_corpus,
)
from chemparseplot.plot.neb_map import MapReference, fit_neb_map, plot_neb_map
from chemparseplot.plot.neb_viewer import write_neb_explorer
from chemparseplot.plot.theme import save_web_pair
from PIL import Image

_ARCHIVE = "e03f7bd33e0769cf98ac84f083a2989d0308d851bd9801ea21bf610d63dfead7"
_SOURCE = (
    "https://raw.githubusercontent.com/HaoZeke/nebviz_repro/"
    "5d3316132dcc20a88647ff76f626f3a515147980/"
)
_MEMBER = re.compile(
    r"results/02_neb/([^/]+)/(neb_\d+\.dat|neb_path_\d+\.con|results\.dat)"
)
_MAX_BYTES = 2_000_000


@dataclass(frozen=True)
class Case:
    """Archive key, figure caption and checked comparison coordinates."""

    name: str
    title: str
    label: str
    reference: str
    digest: str


CASES = {
    "system_100": Case(
        "cycloaddition",
        "Ethylene cycloaddition",
        "ORCA",
        "eonRuns/resources/ewNEB/configurations/system100-sp.xyz",
        "74fd1c4ad5e3dcb96b09f3143d837fdda6cc333e5efdd63f45119cb349a093b5",
    ),
    "11_grignard": Case(
        "grignard",
        "Grignard addition",
        "Birkholz",
        "eonRuns/resources/icFSM/birkholz/11_grignard/ts.xyz",
        "e7ff97470c7a7aae90f96692858008af866efdb3961d46c450de524a80b7b7a5",
    ),
    "bicyclobutane_05": Case(
        "bicyclobutane",
        "Bicyclobutane ring opening",
        "mlFSM",
        "eonRuns/resources/mlFSM/05_bicyclobutane/ts.xyz",
        "6dae029122c31213623747082c1137c95c6db130447e0e039ac6ae922b567845",
    ),
}


def unpack(archive, output):
    """Read only the numbered tables, coordinate sequences and energy references."""
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != _ARCHIVE:
            msg = "Expected nebviz_results.tar.xz from the MethodsX record"
            raise ValueError(msg)
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r|xz") as bundle:
            for member in bundle:
                match = _MEMBER.fullmatch(member.name)
                if match is None or match[1] not in CASES:
                    continue
                if not member.isfile() or not 0 < member.size <= _MAX_BYTES:
                    raise ValueError(member.name)
                path = output / match[1] / match[2]
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as src, path.open("xb") as dst:
                    dst.write(src.read())


def reference_point(case, final, folder, repo):
    """Group each element in the band's order without reflecting the reference."""
    if repo is None:
        response = httpx.get(_SOURCE + case.reference, timeout=60)
        response.raise_for_status()
        source = response.content
    else:
        source = (repo / case.reference).read_bytes()
    if hashlib.sha256(source).hexdigest() != case.digest:
        msg = f"Reference checksum mismatch for {case.label}"
        raise ValueError(msg)
    path = folder / "reference.xyz"
    path.write_bytes(source)
    raw = read(path)
    first, last = final.atoms[0], final.atoms[-1]
    # The archive groups species in order of first appearance. The XYZ files
    # retain the same ordering within each element. Match each occurrence once.
    mapping = np.empty(len(first), dtype=int)
    np.testing.assert_array_equal(np.sort(raw.numbers), np.sort(first.numbers))
    for number in np.unique(first.numbers):
        mapping[first.numbers == number] = np.flatnonzero(raw.numbers == number)
    ordered = raw[mapping]
    r, p = native_rmsd([ordered], (first, last))
    return MapReference(case.label, float(r[0]), float(p[0]), ordered)


def _export_maps(output, stem, data, atoms, title, projected):
    def render(theme):
        return plot_neb_map(
            data, atoms, title=title, show_height=projected, theme=theme.name
        )

    fig = plot_neb_map(data, atoms, title=title, show_height=projected)
    try:
        fig.savefig(output / f"{stem}.pdf", dpi=210)
        fig.savefig(output / f"{stem}.png", dpi=200)
    finally:
        plt.close(fig)
    for preview in save_web_pair(render, output / stem, dpi=200):
        with Image.open(preview) as image:
            image.thumbnail((1450, 1300), Image.Resampling.LANCZOS)
            image.save(preview, optimize=True)


def draw(name, folder, output, repo):
    """Check every table against its frames, then work from the resulting corpus."""
    case = CASES[name]
    steps = read_legacy_neb_history(folder, pbc=False)
    corpus = write_neb_corpus(folder / "readcon.db", steps)
    bands = read_neb_history(corpus)
    for source, stored in zip(steps, bands, strict=True):
        np.testing.assert_array_equal(source.profile(), stored.profile())
        np.testing.assert_array_equal(source.energy, stored.energy)
        for a, b in zip(source.atoms, stored.atoms, strict=True):
            np.testing.assert_array_equal(a.positions, b.positions)
            np.testing.assert_array_equal(a.arrays["atom_id"], b.arrays["atom_id"])
    final = bands[-1]
    point = reference_point(case, final, folder, repo)
    table = history_to_landscape_df(bands)
    table.write_csv(folder / "observations.csv")
    values = {key: table[key].to_numpy() for key in ("r", "p", "grad_r", "grad_p")}
    scale = estimate_rbf_smoothing(table)
    for projected in (False, True):
        data = fit_neb_map(
            **values,
            steps=table["step"].to_numpy(),
            energy=table["z"].to_numpy(),
            references=[point],
            project_path=projected,
            method="grad_imq",
            rbf_smooth=scale,
            surface_fit={"optimize": False, "smoothing": 0.001},
        )
        if (
            not np.isfinite(data.field.values).all()
            or data.field.relative_variance is None
        ):
            msg = "A full GP field and relative variance grid are required"
            raise ValueError(msg)
        stem = case.name + ("-height" if projected else "")
        _export_maps(output, stem, data, final.atoms, case.title, projected)
        if projected:
            write_neb_explorer(
                output / f"{case.name}.html", data, final.atoms, title=case.title
            )
        field = data.field
        peak = data.highest
        report = {
            "file": stem,
            "bands": len(bands),
            "samples": len(data.samples),
            "last_band": final.band,
            "highest_image": peak,
            "energy_eV": float(data.energy[peak]),
            "projected": projected,
            "highest_xy_A": data.positions[peak].tolist(),
            "reference_xy_A": data.reference_xy[0].tolist(),
            "length_scale_A": float(scale),
            "method": field.method,
            "range_eV": [float(field.values.min()), float(field.values.max())],
            "max_last_band_residual_eV": float(
                np.max(np.abs(field.residuals[-len(final.atoms) :]))
            ),
        }
        print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "directory", type=Path, help="New directory for corpora and figures"
    )
    parser.add_argument(
        "--references", type=Path, help="Local nebviz_repro checkout for offline use"
    )
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    unpack(args.archive, args.directory)
    for name in CASES:
        draw(name, args.directory / name, args.directory, args.references)


if __name__ == "__main__":
    main()
