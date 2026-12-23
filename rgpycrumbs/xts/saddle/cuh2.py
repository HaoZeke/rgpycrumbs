"""Plot XTS CuH2 paths in H–H separation and height above the slab."""

import argparse
import ast
import re
from pathlib import Path

import numpy as np

from rgpycrumbs._numerics import blue_norm2_rows


def cuh2_potential():
    """Return the CuH2 slab potential used by the XTS examples."""
    from pypotlib.systems import cu_slab_h2 as cuh2slab

    return cuh2slab.CuH2PotSlab()


def prepare_scatter_points(band, atoms):
    """Project H-pair or full Cartesian images onto the pypotlib coordinates."""
    hydrogens = atoms.numbers == 1
    copper = atoms.numbers == 29
    if hydrogens.sum() != 2 or not copper.any():
        msg = "CuH2 requires two H atoms and a Cu slab"
        raise ValueError(msg)
    xyz = np.asarray(band, dtype=float)
    if xyz.ndim == 2 and xyz.shape[1] in (6, 3 * len(atoms)):
        xyz = xyz.reshape(len(xyz), -1, 3)
    if (
        xyz.ndim != 3
        or xyz.shape[1:] not in ((2, 3), (len(atoms), 3))
        or not len(xyz)
        or not np.isfinite(xyz).all()
    ):
        msg = "Each image needs finite Cartesian coordinates for H2 or the full slab"
        raise ValueError(msg)
    if xyz.shape[1] == 2:
        pair = xyz
        surface = atoms.positions[copper, 2].max()
    else:
        pair = xyz[:, hydrogens]
        surface = xyz[:, copper, 2].max(axis=1)
    separation = blue_norm2_rows(pair[:, 1] - pair[:, 0])
    height = pair[:, :, 2].mean(axis=1) - surface
    return np.column_stack((separation, height))


def _reference(path):
    from chemparseplot.parse.eon.con_io import read_first_atoms

    if path is None:
        from rgpycrumbs._aux import get_gitroot

        path = get_gitroot() / "cuh2.con"
    return read_first_atoms(path)


def _surface(atoms):
    from pypotlib.systems import cu_slab_h2 as cuh2slab

    # pypotlib varies the last two atoms when setting the slab distance.
    order = np.argsort(atoms.numbers == 1, kind="stable")
    reference = atoms[order]
    reference.calc = cuh2_potential()
    return cuh2slab.plt_data(
        reference,
        hh_range=cuh2slab.PltRange(low=0.4, high=5),
        h2slab_range=cuh2slab.PltRange(low=-0.05, high=5),
        n_points=cuh2slab.PlotPoints(x_npt=40, y_npt=40),
    ).pltpts


def plot_band(
    _index, _band, _k, _method="xts", _opt="SD", _ci="False", *, atoms=None, grid=None
):
    """Save a contour map with the actual XTS band and highlighted endpoints."""
    import matplotlib.pyplot as plt
    from pypotlib.systems import cu_slab_h2 as cuh2slab

    atoms = _reference(None) if atoms is None else atoms
    points = prepare_scatter_points(_band, atoms)
    grid = _surface(atoms) if grid is None else grid
    plot = cuh2slab.contour_plot(grid)
    fig = plot.gcf()
    try:
        ax = fig.axes[0]
        ax.plot(*points.T, "o-", color="white", markeredgecolor="#14334b", lw=1.6)
        ax.scatter(
            *points[[0, -1]].T, color=["#72dbc2", "#fc985b"], ec="#14334b", zorder=3
        )
        ax.set(
            xlabel="H–H distance (Å)",
            ylabel="Height above Cu (Å)",
            title=f"{_method} band {_index}  ·  {_opt}  ·  CI {_ci}  ·  k = {_k}",
        )
        fig.axes[1].set_ylabel("Relative energy (eV)")
        path = Path(f"neb_path_{_method}_{_opt}_{_ci}_{_index:04d}.png")
        fig.savefig(path, dpi=220, bbox_inches="tight")
        return path
    finally:
        plt.close(fig)


def iteration_bands(lines, n_images):
    """Group XTS log images into complete bands."""
    if n_images < 2:
        msg = "Each band needs at least two images"
        raise ValueError(msg)
    pattern = re.compile(r"Iteration\s+\d+:\s*(\[.*\])")
    rows = [ast.literal_eval(m[1]) for line in lines if (m := pattern.search(line))]
    if not rows:
        msg = "No XTS iteration images found"
        raise ValueError(msg)
    images = np.vstack(rows)
    if len(images) % n_images:
        msg = f"{len(images)} images do not form whole bands of {n_images}"
        raise ValueError(msg)
    return images.reshape(-1, n_images, *images.shape[1:])


def main():
    """Plot all bands in an XTS optimizer log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nimgs", type=int, required=True, help="Images per band")
    parser.add_argument("--ifile", type=Path, default=Path("output.txt"))
    parser.add_argument("--structure", type=Path, help="CuH2 reference CON file")
    parser.add_argument("--spring_const", default="8.2")
    args = parser.parse_args()
    bands = iteration_bands(args.ifile.read_text().splitlines(), args.nimgs)
    atoms = _reference(args.structure)
    prepare_scatter_points(bands[0], atoms)
    grid = _surface(atoms)
    for index, band in enumerate(bands):
        plot_band(index, band, args.spring_const, atoms=atoms, grid=grid)


if __name__ == "__main__":
    main()
