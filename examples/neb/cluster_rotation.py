#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "ase", "numpy", "polars", "readcon", "readcon-db", "readcon-ops",
#   "chemparseplot[neb,plot]", "rgpycrumbs", "pydseamslib",
#   "rgmin", "rgpot", "rgsaddle",
# ]
# [tool.uv.sources]
# chemparseplot = { git = "https://github.com/HaoZeke/chemparseplot", rev = "ea00cdbec4a2fbed93372b6a4cd5bd2e52728919" }
# rgpycrumbs = { git = "https://github.com/HaoZeke/rgpycrumbs", rev = "05be1ece393cd5f80e5ff72f7de1281888d2fa34" }
# readcon-ops = { git = "https://github.com/lode-org/readcon-ops", rev = "d05ab65b4f15b5fe0019cb684e060a3c3e60b948" }
# ///
"""Follow a Berry pseudorotation from a construction in memory into readcon-db.

The five equivalent sites interact through a shifted Lennard-Jones potential
with epsilon = 1 eV, sigma = 1 angstrom and a 15 angstrom cutoff. The Ne symbol
is a site label. Atom IDs, including those of the two axial sites, stay fixed.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import chemparseplot
import numpy as np
import rgmin
import rgpot
import rgsaddle
from chemparseplot.parse.eon.contacts import band_contacts
from chemparseplot.parse.eon.neb_history import (
    history_to_landscape_df,
    read_neb_history,
    write_neb_corpus,
)
from chemparseplot.parse.trajectory.band_h5 import READCON, NebBand, band_frames

import rgpycrumbs

NUMBERS = np.full(5, 10, dtype=np.int32)
TOLERANCE = 0.001


def endpoints():
    """Exchange the axial pair and a pair of equatorial sites."""
    side = 2 ** (1 / 6)
    r = side / np.sqrt(3)
    h = side * np.sqrt(2 / 3)
    start = np.array(
        [
            [0, 0, h],
            [0, 0, -h],
            [r, 0, 0],
            [-r / 2, side / 2, 0],
            [-r / 2, -side / 2, 0],
        ]
    )
    end = start[[3, 4, 2, 0, 1]][:, [0, 2, 1]]
    return start.flatten(), end.flatten()


def optimize(n_images, method):
    """Yield every evaluated band with the energy and force on each bead."""
    potential = rgpot.LJClusterPot(u0=1.0, psi=1.0, cutoff=15.0)
    box = np.zeros((3, 3))

    def evaluate(x):
        result = potential.evaluate(x.reshape(-1, 3).copy(), NUMBERS, box)
        return float(result["energy"]), -np.asarray(result["forces"]).ravel()

    minima = []
    for end in endpoints():
        _, minimum = rgmin.minimize(evaluate, end, gtol=1e-7, require_convergence=True)
        minima.append(minimum)
    rgpycrumbs.please_cite("rgmin")
    rgpycrumbs.please_cite("rgpot")

    def surface(images):
        rows = [evaluate(x) for x in images]
        energy, gradients = zip(*rows, strict=True)
        return np.array(energy), np.stack(gradients)

    path = rgsaddle.Band(
        np.linspace(*minima, n_images),
        k=5,
        method=method,
        climb=True,
        force_tol=TOLERANCE,
        max_move=0.05,
        time_step=0.025,
    )
    for _ in range(1200):
        report = path.step(surface)
        energies, gradients, _projected = path.evaluation()
        xyz = path.positions()
        rgpycrumbs.please_cite("rgsaddle")
        summary = {
            "optimizer": method,
            "iteration": report.iteration,
            "max_force": report.max_force,
            "ci_index": report.ci_index,
            "converged": report.status == 1,
        }
        if report.ci_index >= 0:
            summary["max_energy_image"] = report.ci_index
        band = NebBand(
            READCON,
            xyz.reshape(n_images, -1, 3),
            energies,
            gradients.reshape(n_images, -1, 3),
            NUMBERS,
            summary=summary,
        )
        yield band_frames(band, band_index=report.iteration, include_summary=True)
        if report.status == 1:
            return
        if report.status != 0:
            break
    msg = f"Unconverged path, residual {report.max_force} eV/angstrom"
    raise RuntimeError(msg)


def run(directory, images=15, method="lbfgs", cutoff=1.32):
    """Write a corpus, a table of mapped observations and the final cutoff graph."""
    steps = read_neb_history([f for band in optimize(images, method) for f in band])
    directory.mkdir(parents=True, exist_ok=False)
    corpus = write_neb_corpus(directory / "readcon.db", steps)
    stored = read_neb_history(corpus)
    for source, target in zip(steps, stored, strict=True):
        np.testing.assert_allclose(target.energy, source.energy, atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            target.parallel_force, source.parallel_force, atol=1e-8, rtol=0
        )
    final = stored[-1]
    measured = history_to_landscape_df(stored)
    measured.write_csv(directory / "observations.csv")
    graph = band_contacts(final.atoms, cutoff=cutoff)
    result = {
        "epsilon_eV": 1.0,
        "sigma_angstrom": 1.0,
        "cutoff_angstrom": cutoff,
        "max_force_eV_per_angstrom": final.metadata["max_force"],
        "iterations": len(stored),
        "images": images,
        "highest": int(np.argmax(final.energy)),
        "barrier_eV": float(np.max(final.energy) - final.energy[0]),
        "contact_graphs": [asdict(step) for step in graph],
    }
    (directory / "path.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for pkg in (chemparseplot, rgpycrumbs):
        (directory / f"{pkg.__name__}.bib").write_text(
            pkg.citation_bibtex(), encoding="utf-8"
        )
    print(f"{len(stored)} bands, {images} beads, barrier {result['barrier_eV']:.6f} eV")
    for step in graph:
        if step.entered or step.left:
            print(f"Image {step.index}: +{step.entered} -{step.left}, rings {step.rings}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New directory for the results")
    parser.add_argument("--images", type=int, default=15)
    parser.add_argument("--method", choices=("lbfgs", "fire"), default="lbfgs")
    parser.add_argument(
        "--cutoff", type=float, default=1.32, help="Contact radius in angstrom"
    )
    args = parser.parse_args()
    run(args.directory, args.images, args.method, args.cutoff)
