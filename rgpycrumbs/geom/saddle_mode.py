"""Draw the imaginary normal mode of an isolated molecular saddle."""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "rgpycrumbs>=1.18.1,<2",
#   "ase>=3.23",
#   "click",
#   "numpy",
#   "matplotlib",
#   "xyzrender==0.3.8",
# ]
# ///

import hashlib
import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import click
import numpy as np
from ase.io import read, write
from ase.units import _amu, _e, _hbar, invcm
from ase.vibrations import Vibrations

from rgpycrumbs._numerics import blue_norm2_rows


def internal_modes(atoms, hessian):
    """Signed wavenumbers and mass-normalized Cartesian modes in atom order."""
    if any(atoms.pbc):
        raise ValueError("Rigid-body projection requires an isolated molecule")
    masses = atoms.get_masses()
    centered = atoms.positions - atoms.get_center_of_mass()
    root_mass = np.repeat(np.sqrt(masses), 3)
    translations = [np.tile(axis, len(atoms)) for axis in np.eye(3)]
    rotations = [np.cross(axis, centered).ravel() for axis in np.eye(3)]
    rigid = root_mass[:, None] * np.column_stack(translations + rotations)
    basis, sv, _ = np.linalg.svd(rigid, full_matrices=True)
    internal = basis[:, np.count_nonzero(sv > sv[0] * 1e-10) :]
    weighted = hessian / np.outer(root_mass, root_mass)
    values, vectors = np.linalg.eigh(internal.T @ weighted @ internal)
    scale = _hbar * 1e10 / (np.sqrt(_amu * _e) * invcm)
    frequencies = scale * np.sign(values) * np.sqrt(abs(values))
    modes = ((internal @ vectors) / root_mass[:, None]).T.reshape(-1, len(atoms), 3)
    return frequencies, modes


@click.command()
@click.argument("geometry", type=click.Path(exists=True, path_type=Path))
@click.argument("cache", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--delta",
    required=True,
    type=click.FloatRange(min=0, min_open=True),
    help="Central finite-displacement step in angstrom.",
)
@click.option("--plane", type=click.Choice(["xy", "xz", "yz"]), default="xy")
@click.option(
    "--azimuth",
    type=float,
    default=0.0,
    help="Rotate the view about its vertical axis in degrees.",
)
@click.option(
    "--arrow-length",
    default=0.75,
    type=click.FloatRange(min=0, min_open=True),
    help="Longest displayed three-dimensional arrow, in angstrom.",
)
@click.option("--output", required=True, type=click.Path(path_type=Path))
@click.option("--report", required=True, type=click.Path(path_type=Path))
def main(geometry, cache, delta, plane, azimuth, arrow_length, output, report):
    """Plot a first-order saddle from GEOMETRY and its ASE vibrations CACHE."""
    plt = import_module("matplotlib.pyplot")
    render = import_module("xyzrender").render
    VectorArrow = import_module("xyzrender.types").VectorArrow

    atoms = read(geometry)
    records = [
        cache / f"cache.{i}{axis}{sign}.json"
        for i in range(len(atoms))
        for axis in "xyz"
        for sign in "+-"
    ]
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in records}
    hessian = (
        Vibrations(atoms, name=str(cache), delta=delta).get_vibrations().get_hessian_2d()
    )
    frequencies, modes = internal_modes(atoms, hessian)
    if np.count_nonzero(frequencies < 0) != 1:
        raise click.ClickException("Expected one negative internal frequency")
    mode = modes[0]
    # Both signs describe the same normal mode. Fix the largest component positive.
    mode *= np.sign(mode.flat[np.abs(mode).argmax()])
    coords = atoms.positions - atoms.get_center_of_mass()
    x, y = (np.eye(3)["xyz".index(c)] for c in plane)
    rotation = np.column_stack([x, y, np.cross(x, y)])
    theta = np.deg2rad(azimuth)
    c, s = np.cos(theta), np.sin(theta)
    rotation = rotation @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    positions = coords @ rotation
    vectors = mode / blue_norm2_rows(mode).max() * arrow_length
    arrows = [
        VectorArrow(v, pos, color="#b33127", host_atom=i, draw_on_top=True, width=1.1)
        for i, (pos, v) in enumerate(zip(positions, vectors @ rotation, strict=True))
    ]
    with TemporaryDirectory() as tmp:
        xyz, image = Path(tmp) / "frame.xyz", Path(tmp) / "mode.png"
        picture = atoms.copy()
        picture.positions = positions
        write(xyz, picture, format="xyz")
        render(
            xyz,
            config="paton",
            orient=False,
            hy=True,
            vector=arrows,
            canvas_size=900,
            output=image,
        )
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(plt.imread(image))
        ax.axis("off")
        ax.set_title(f"Saddle unstable mode · {abs(frequencies[0]):.1f}i cm⁻¹")
        fig.text(
            0.5,
            0.055,
            f"Longest arrow scaled to {arrow_length:g} Å",
            ha="center",
            fontsize=8,
        )
        fig.savefig(output, bbox_inches="tight", dpi=240)
        plt.close(fig)
    result = {
        "geometry_sha256": hashlib.sha256(geometry.read_bytes()).hexdigest(),
        "displaced_force_sha256": digests,
        "displacement_angstrom": delta,
        "symbols": atoms.get_chemical_symbols(),
        "masses_u": atoms.get_masses().tolist(),
        "positions_angstrom": atoms.positions.tolist(),
        "signed_frequencies_cm-1": frequencies.tolist(),
        "mass_normalized_cartesian_mode_u^-1/2": mode.tolist(),
        "display_vectors_angstrom": vectors.tolist(),
        "display_rotation": rotation.tolist(),
        "additional_potential_evaluations": 0,
    }
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
