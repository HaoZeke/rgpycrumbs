"""Inputs to ten scientific illustrations. Every position comes from a structure."""

import gzip
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from ase.build import molecule
from chemparseplot.parse.eon.con_io import read_con_as_ase
from chemparseplot.parse.eon.dimer_trajectory import load_dimer_trajectory
from chemparseplot.parse.orca.geomscan import extract_energy_data
from chemparseplot.parse.plumed import calculate_fes_from_hills
from chemparseplot.parse.qmcpack.scalars import parse_dmc_dat
from chemparseplot.plot.rings import ring_report
from scipy.integrate import solve_ivp
from scipy.optimize import root
from scipy.spatial.distance import pdist

from rgpycrumbs.func.muller_brown import muller_brown, muller_brown_gradient

ROOT = Path(__file__).resolve().parents[2]
TUTORIALS = ROOT / "docs/orgmode/tutorials/data"


def descent(saddle, direction):
    """Trace one branch of the unstable manifold under gradient descent."""
    result = solve_ivp(
        lambda _, point: -muller_brown_gradient(point),
        (0, 0.1),
        saddle + 1e-4 * direction,
        rtol=1e-8,
        atol=1e-10,
    )
    if not result.success:
        raise RuntimeError(result.message)
    branch = np.vstack([saddle, result.y.T])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(branch, axis=0), axis=1))]
    return np.column_stack(
        [np.interp(np.linspace(0, arc[-1], 200), arc, axis) for axis in branch.T]
    )


def reaction_network():
    """Find three minima, two index-one saddles and their downhill branches."""
    minima, saddles, paths = [], [], []
    for guess in [
        (-0.56, 1.44),
        (-0.05, 0.47),
        (0.62, 0.03),
        (-0.82, 0.62),
        (0.21, 0.29),
    ]:
        solution = root(muller_brown_gradient, guess)
        if not solution.success or np.linalg.norm(solution.fun) > 1e-6:
            raise ValueError(f"No stationary point from {guess}")
        p = solution.x
        delta = 1e-5
        hessian = np.column_stack(
            [
                (muller_brown_gradient(p + d) - muller_brown_gradient(p - d))
                / (2 * delta)
                for d in np.eye(2) * delta
            ]
        )
        values, vectors = np.linalg.eigh(hessian)
        if np.all(values > 0):
            minima.append(p)
        elif values[0] < 0 < values[1]:
            saddles.append(p)
            paths.extend(descent(p, sign * vectors[:, 0]) for sign in (-1, 1))
    if len(minima) != 3 or len(saddles) != 2 or min(pdist(minima + saddles)) < 0.01:
        raise ValueError("Unexpected topology of the Müller–Brown potential")
    for path in paths:
        if np.max(np.diff(muller_brown(path.T))) > 1e-6:
            raise ValueError("Uphill step on a descent branch")
        if np.linalg.norm(minima - path[-1], axis=1).min() > 1e-5:
            raise ValueError("Descent does not end at a minimum")
    return np.array(minima), np.array(saddles), paths


def periodic_hills():
    """A synthetic angular trajectory whose hills cross the periodic seam."""
    t = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    angles = np.column_stack(
        (t + 0.7 * np.sin(2 * t), 2.1 * np.sin(t + 0.6) + 0.42 * np.cos(3 * t))
    )
    angles = (angles + np.pi) % (2 * np.pi) - np.pi
    table = np.column_stack(
        (np.arange(1, len(t) + 1), angles, np.tile((0.27, 0.31, 1, 1), (len(t), 1)))
    )
    limits = (-np.pi, np.pi)
    hills = {"hillsfile": table, "pcv1": limits, "pcv2": limits, "per": [True, True]}
    final = calculate_fes_from_hills(hills, npoints=192)
    if not np.allclose(final.fes[0], final.fes[-1]) or not np.allclose(
        final.fes[:, 0], final.fes[:, -1]
    ):
        raise ValueError("Periodic endpoints have different bias")
    return hills, -final.fes.min()


@dataclass
class Inputs:
    """Lazy data access allows rendering one scene independently."""

    landfold: Path
    chemparseplot: Path
    pentamer: Path

    @cached_property
    def cage(self):
        atoms = molecule("C60")
        report = ring_report(
            atoms.get_chemical_symbols(), atoms.positions, cutoff=1.65, max_depth=6
        )
        if report.census != {5: 12, 6: 20} or len(report.bonds) != 90:
            raise ValueError("Expected the closed 32-face carbon cage")
        return atoms.positions, report

    @cached_property
    def clusters(self):
        folder = self.landfold / "examples/cosmo-lj38"
        results = []
        for label in ("fcc", "ico"):
            xyz = np.loadtxt(folder / f"lj38_{label}.xyz", skiprows=2, usecols=(1, 2, 3))
            r = pdist(xyz)
            reduced_energy = 4 * (r**-12 - r**-6).sum()
            results.append((xyz, reduced_energy))
        return results

    @cached_property
    def committor(self):
        folder = self.landfold / "examples/cosmo-lj38"
        observations = np.loadtxt(folder / "ts.all")
        projection = np.loadtxt(folder / "out/ts.proj")
        if projection.shape != (len(observations), 2):
            raise ValueError("Project exactly one point per committor")
        np.testing.assert_array_equal(
            np.loadtxt(folder / "out/ts.cv"), observations[:, 2:]
        )
        q = observations[:, 1]
        if not np.all((0 <= q) & (q <= 1)):
            raise ValueError("Invalid committor probability")
        return projection, q

    @cached_property
    def hydrogen(self):
        file = self.chemparseplot / "doc/source/tutorials/orca/data/scanuhf.gz"
        with gzip.open(file, "rt") as source:
            x, y = extract_energy_data(source.read(), "Actual")
        return x.to("angstrom").magnitude, (y - y.min()).to("electron_volt").magnitude

    @cached_property
    def bands(self):
        folder = TUTORIALS / "diels_alder"
        profiles = [
            np.loadtxt(folder / f"neb_{step:03d}.dat", skiprows=1)
            for step in (0, 5, 10, 14)
        ]
        atoms = read_con_as_ase(folder / "neb_path_014.con")
        if len(atoms) != len(profiles[-1]):
            raise ValueError("The final profile does not match the structure count")
        return profiles, atoms

    @cached_property
    def saddle(self):
        return load_dimer_trajectory(TUTORIALS / "ethane/saddle_search")

    @cached_property
    def solvers(self):
        summary = json.loads((self.pentamer / "summary.json").read_text())
        runs = []
        for kind in ("standard", "gp"):
            info = summary[kind]
            path = np.loadtxt(self.pentamer / kind / "profile.dat")
            frames = read_con_as_ase(self.pentamer / kind / "band.con")
            if (
                not info["converged"]
                or len(path) != len(frames)
                or len(path) != info["validation_calls"]
            ):
                raise ValueError(f"Expected a converged, re-evaluated path for {kind}")
            np.testing.assert_allclose(path[:, 1].max() - path[0, 1], info["barrier_eV"])
            runs.append((path, frames, info))
        return runs

    @cached_property
    def potential(self):
        x = np.linspace(-1.45, 1.18, 430)
        y = np.linspace(-0.35, 2.04, 390)
        return x, y, muller_brown(np.meshgrid(x, y)), reaction_network()

    @cached_property
    def bias(self):
        return periodic_hills()

    @cached_property
    def diffusion(self):
        return parse_dmc_dat(ROOT / "tests/fixtures/qmcpack/ts-h2o.s001.dmc.dat")
