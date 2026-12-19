#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "ase",
#   "click",
#   "numpy",
#   "readcon>=0.17.1",
#   "readcon-db>=0.3.1",
#   "gpridge==1.0.0",
#   "chemparseplot[neb,plot]",
#   "rgpycrumbs",
# ]
# [tool.uv.sources]
# rgpycrumbs = { git = "https://github.com/HaoZeke/rgpycrumbs", rev = "d840f58c829ff02d886018df998284912c1a7abc" }
# chemparseplot = { git = "https://github.com/HaoZeke/chemparseplot", rev = "f6d2c84a50f1d9d51227e01d39948d1b9237ee98" }
# ///
"""Compare standard NEB and GP-NEB on an isolated Lennard-Jones cluster.

Use matching CON endpoints in the same orientation and atom order. The
calculation uses GPRidge's reduced Lennard-Jones potential for every pair.
Species label the sites for structure drawing. The storage cell is ignored.
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np

from rgpycrumbs import please_cite


def run_band(start, end, *, gp: bool, interior: int, tolerance: float):
    """Return a re-evaluated band, all optimizer calls and solver energies."""
    from chemparseplot.parse.trajectory.band_h5 import GPRIDGE, NebBand, Observations
    from gpridge import (
        GPNEBConfig,
        NEBMode,
        PotentialWrapper,
        neb_search_potential,
        potential_lj,
    )

    numbers = start.numbers.astype(np.int32)
    if len(numbers) < 2 or not np.array_equal(numbers, end.numbers):
        msg = "Endpoints need matching species in file order and at least two atoms"
        raise ValueError(msg)
    if not np.isfinite(tolerance) or tolerance <= 0 or interior < 1:
        msg = "The force tolerance and number of interior images must be positive"
        raise ValueError(msg)
    rows = []

    def evaluate(xyz):
        value, gradient = potential_lj(np.asarray(xyz).ravel(), len(numbers))
        return value, np.asarray(gradient).reshape(-1, 3)

    def forces(positions, atomic_numbers, cell):
        if not np.array_equal(numbers, atomic_numbers) or np.any(cell):
            msg = "Expected the isolated cluster in endpoint atom order"
            raise ValueError(msg)
        energy, gradient = evaluate(positions)
        rows.append((positions.copy().reshape(-1, 3), energy, gradient.copy()))
        return energy, -gradient.reshape(positions.shape)

    config = GPNEBConfig()
    config.mode = NEBMode.GP_OIE if gp else NEBMode.Standard
    config.max_outer_iter = 200 if gp else 2000
    config.conv_tol = tolerance
    config.verbose = False
    potential = PotentialWrapper.from_rgpot(forces)
    result = neb_search_potential(
        potential,
        numbers,
        np.zeros((3, 3)),
        start.positions.ravel(),
        end.positions.ravel(),
        interior,
        config,
    )
    reported = np.asarray(result.image_energies()).copy()
    if len(reported) != interior + 2 or not rows:
        msg = "The solver returned an incomplete path or no observations"
        raise ValueError(msg)
    xyz = np.stack([result.image_positions(i) for i in range(len(reported))])
    xyz = xyz.reshape(len(reported), len(numbers), 3)
    # GP steps may report predictions at images that the oracle never saw.
    # Measure all final energies and gradients together for the force profile.
    measured = [evaluate(image) for image in xyz]
    energy = np.array([item[0] for item in measured])
    gradients = np.stack([item[1] for item in measured])
    summary = {
        "converged": bool(result.converged),
        "oracle_calls": int(result.oracle_calls),
        "validation_calls": len(measured),
        "max_energy_image": int(np.argmax(energy)),
        "barrier_eV": float(energy.max() - energy[0]),
        "solver_barrier_eV": float(result.barrier_energy),
        "largest_energy_error_eV": float(np.max(np.abs(energy - reported))),
    }
    band = NebBand(GPRIDGE, xyz, energy, gradients, numbers, summary=summary)
    obs = Observations(
        np.stack([row[0] for row in rows]),
        np.array([row[1] for row in rows]),
        np.stack([row[2] for row in rows]),
        numbers,
    )
    please_cite("gpridge")
    if gp:
        please_cite("gp_neb")
    return band, obs, reported


@click.command()
@click.argument("reactant", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("product", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--output", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option("--interior", type=click.IntRange(1), default=7, show_default=True)
@click.option(
    "--tolerance",
    type=click.FloatRange(min=0, min_open=True),
    default=0.05,
    show_default=True,
)
def main(reactant, product, output, interior, tolerance):
    """Run two isolated LJ bands from REACTANT to PRODUCT and check each image."""
    from chemparseplot.parse.eon.con_io import read_first_atoms
    from chemparseplot.parse.eon.neb_history import read_neb_history, write_neb_corpus
    from chemparseplot.parse.trajectory.band_h5 import (
        GPRIDGE,
        band_frames,
        path_coordinates,
        write_band_con,
        write_band_h5,
        write_observation_archive,
    )

    start = read_first_atoms(reactant)
    end = read_first_atoms(product)
    if output.exists():
        msg = f"Choose a new output directory. {output} exists."
        raise click.ClickException(msg)
    results = {}
    for method in ("standard", "gp"):
        try:
            band, obs, reported = run_band(
                start, end, gp=method == "gp", interior=interior, tolerance=tolerance
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        folder = output / method
        folder.mkdir(parents=True)
        steps = read_neb_history(band_frames(band, include_summary=True))
        write_neb_corpus(folder / "band.con.corpus", steps)
        stored = write_observation_archive(obs, folder / "obs-archive")
        if stored != len(obs):
            msg = f"{method} stored {stored} of {len(obs)} oracle evaluations"
            raise click.ClickException(msg)
        write_band_h5(band, folder / "band.h5", layout=GPRIDGE, observations=obs)
        write_band_con(band, folder / "band.con")
        distance, force = path_coordinates(band)
        np.savetxt(
            folder / "profile.dat",
            np.column_stack((distance, band.energies, reported, force)),
            header="arc_length energy_eV solver_energy_eV parallel_force",
        )
        stats = dict(band.summary, recorded_calls=len(obs), archived_calls=stored)
        results[method] = stats
        status = "converged" if stats["converged"] else "unconverged"
        click.echo(
            f"{method} {status}, barrier {stats['barrier_eV']:.6f} eV, "
            f"{stats['oracle_calls']} solver calls + {stats['validation_calls']} checks"
        )
    (output / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    if not all(row["converged"] for row in results.values()):
        msg = "At least one band did not reach the force tolerance"
        raise click.ClickException(msg)


if __name__ == "__main__":
    main()
