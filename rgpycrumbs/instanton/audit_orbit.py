# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "chemparseplot[plot]>=1.19.0,<2",
#   "click",
#   "matplotlib",
#   "numpy",
#   "readcon>=0.17.1",
#   "rgpycrumbs>=1.18.1,<2",
# ]
# ///
"""Reconstruct and score the evaluated nodes of a spectral instanton orbit."""

import json
from dataclasses import asdict
from pathlib import Path

import click
import numpy as np
from chemparseplot.parse import spectral_instanton
from chemparseplot.units import Q_

from rgpycrumbs._constants import BOLTZMANN, HARTREE
from rgpycrumbs.instanton.orbit import proton_transfer_geometry, reconstruct_orbit


def _read_source(source, beta, cosines, reference_ev):
    """Return the evaluations, the orbit settings and the record of an orbit file."""
    options = {"--beta": beta, "--cosines": cosines, "--reference-ev": reference_ev}
    if source.is_dir():
        absent = [name for name, value in options.items() if value is None]
        if absent:
            raise click.UsageError(f"an oracle batch also needs {', '.join(absent)}")
        batch = spectral_instanton.read_oracle_batch(source)
        return batch, beta, cosines, reference_ev, None
    given = [name for name, value in options.items() if value is not None]
    if given:
        raise click.UsageError(f"an orbit file already sets {', '.join(given)}")
    read_orbit = getattr(spectral_instanton, "read_orbit", None)
    if read_orbit is None:
        raise click.ClickException("reading an orbit file needs a newer chemparseplot")
    record = read_orbit(source)
    if record.missing:
        raise ValueError(f"the orbit has no evaluation at nodes {list(record.missing)}")
    beta = HARTREE / (BOLTZMANN * float(record.temperature.to("kelvin").magnitude))
    reference_ev = float(record.reference.to("eV").magnitude)
    return record.batch, beta, record.cosines, reference_ev, record


def _transfer_geometry(data, atom_ids):
    """Measure a proton transfer between atoms given by their CON identifiers."""
    if not np.allclose(data.angles.to("degree").magnitude, 90):
        raise ValueError("--transfer-ids currently requires an orthorhombic cell")
    for atom_id in atom_ids:
        if atom_id not in data.atom_ids:
            raise ValueError(f"atom {atom_id} is not in the orbit")
    return proton_transfer_geometry(
        data.positions.to("angstrom").magnitude,
        data.cell.to("angstrom").magnitude,
        tuple(data.atom_ids.index(atom_id) for atom_id in atom_ids),
    )


def _plot_energy(path, phase, energy, reference):
    import matplotlib.pyplot as plt
    from chemparseplot.plot.spectral_instanton import plot_orbit_energy

    fig, ax = plt.subplots()
    plot_orbit_energy(ax, phase, energy, reference)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


@click.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--beta", type=float, help="Inverse temperature in Hartree^-1, for a directory."
)
@click.option(
    "--cosines", type=int, help="Number of cosine coefficients, for a directory."
)
@click.option("--reference-ev", type=float, help="Energy zero in eV, for a directory.")
@click.option("--amu-to-electron-mass", type=float, default=1822.8885, show_default=True)
@click.option(
    "--transfer-ids", type=(int, int, int), help="H, donor, acceptor CON atom IDs."
)
@click.option(
    "--plot", type=click.Path(dir_okay=False, path_type=Path), help="Write a plot."
)
def main(
    *, source, beta, cosines, reference_ev, amu_to_electron_mass, transfer_ids, plot
):
    """Audit a complete half orbit against its measured energies and forces.

    SOURCE is an orbit file, which records its temperature, cosines and energy
    zero, or a directory with the geom-<i>.con and result-<i>.txt files of one
    oracle batch. A directory also needs --beta, --cosines and --reference-ev.
    """
    try:
        data, beta, cosines, reference_ev, record = _read_source(
            source, beta, cosines, reference_ev
        )
        mobile = data.mobile
        positions = data.positions[:, mobile].to("bohr").magnitude
        gradients = -data.forces[:, mobile].to("hartree / bohr").magnitude
        masses = np.repeat(data.masses[mobile].magnitude * amu_to_electron_mass, 3)
        nodes = len(positions)
        phase = np.linspace(0, 0.5, nodes) if record is None else record.phase
        report = reconstruct_orbit(
            positions.reshape(nodes, -1),
            data.energy.to("hartree").magnitude,
            gradients.reshape(nodes, -1),
            masses,
            beta=beta,
            cosines=cosines,
            reference=Q_(reference_ev, "eV").to("hartree").magnitude,
            phase=phase,
        )
        geometry = {} if transfer_ids is None else _transfer_geometry(data, transfer_ids)
        if plot is not None:
            _plot_energy(plot, phase, data.energy, Q_(reference_ev, "eV"))
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    rise = Q_(report.max_potential_rise, "hartree").to("eV").magnitude
    summary = {
        "beta_hartree_inverse": beta,
        "cosines": cosines,
        "orbit_nodes": nodes,
        "reference_ev": reference_ev,
        "action_over_hbar": report.action,
        "kinetic_action_over_hbar": report.kinetic_action,
        "max_mass_weighted_residual": report.residual,
        "max_potential_rise_ev": rise,
        "reconstruction_error_bohr": report.reconstruction_error,
        **geometry,
    }
    if record is not None:
        summary |= {
            "status": "converged" if record.converged else "incomplete",
            "temperature_K": float(record.temperature.to("kelvin").magnitude),
            "fluctuation_nodes": record.fluctuation_nodes,
            "reported_residual": record.residual and asdict(record.residual),
            "producer": record.producer,
        }
    click.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
