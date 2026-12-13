# /// script
# requires-python = ">=3.11"
# dependencies = ["defusedxml"]
# ///
"""Exercise both isolated ring launchers on a fixed graph with a moving centre."""

import csv
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from defusedxml.ElementTree import parse

GEOM = Path(__file__).resolve().parents[1] / "rgpycrumbs" / "geom"


def run(script: str, *args: str, cwd: Path) -> set[str]:
    uv = shutil.which("uv")
    if uv is None:
        raise FileNotFoundError("The ring checks require uv")
    result = subprocess.run(
        [uv, "run", "--no-project", "--script", str(GEOM / script), *args],
        cwd=cwd,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return set(result.stdout.splitlines())


def check(directory: Path) -> None:
    # Each hexagon has unit edges. A single bond joins the two closest vertices.
    ring = [
        (1, 0),
        (0.5, 0.8660254),
        (-0.5, 0.8660254),
        (-1, 0),
        (-0.5, -0.8660254),
        (0.5, -0.8660254),
    ]
    atoms = "".join(f"C {x + offset} {y} 0\n" for offset in (0, 3) for x, y in ring)
    (directory / "rings.xyz").write_text(f"12\nTwo rings\n{atoms}", encoding="utf-8")
    points = "".join(f"1\nCentre\nHe {x} 0 0\n" for x in (0, 1.5, 3))
    (directory / "points.xyz").write_text(points, encoding="utf-8")

    census = run(
        "plt_rings.py", "rings.xyz", "rings.svg", "--cutoff", "1.1", cwd=directory
    )
    assert {"atoms 12", "bonds 13", "rings 2", "census 6:2", "junctions 1"} <= census, (
        census
    )
    drawing = parse(directory / "rings.svg").getroot()
    assert drawing.tag.endswith("svg") and len(drawing)

    report = run(
        "plt_rings_track.py",
        "rings.xyz",
        "points.xyz",
        "--cutoff",
        "1.1",
        "--csv",
        "hops.csv",
        cwd=directory,
    )
    assert {
        "frames 3",
        "queries 1",
        "label_hops 2",
        "block_hops 1",
        "neighbor_hops 1",
        "junction_frames 1",
    } <= report, report
    with (directory / "hops.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["kind"] for row in rows] == ["ring", "junction", "ring"], rows
    assert [row["block_hop"] for row in rows] == ["0", "0", "1"], rows
    assert [row["hop_length"] for row in rows] == ["", "", "1"], rows
    assert (
        rows[0]["terminal_atoms"]
        == rows[1]["terminal_atoms"]
        != rows[2]["terminal_atoms"]
    )


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        check(Path(work))
