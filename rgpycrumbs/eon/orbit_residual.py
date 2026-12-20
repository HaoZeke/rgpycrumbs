"""Measure the periodic Euclidean force residual of a thermal instanton orbit.

The input is a full period sampled at uniform imaginary times. A force provider
evaluates those same geometries independently of the instanton optimization.
"""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "rgpycrumbs>=1.18.1,<2",
#   "ase",
#   "click",
#   "numpy",
#   "rgsafemath>=0.9",
#   "readcon",
#   "scipy",
# ]
# ///

import importlib
import importlib.util
import json
from pathlib import Path

import click
import numpy as np
from rgsafemath import blue_norm2, blue_norm2_rows, dot2

from rgpycrumbs._aux import sha256_file


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _same_values(left, right) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return bool(np.array_equal(left, right))
    return left == right


def euclidean_force_residual(
    positions, forces, masses, temperature, ring_polymer=False, *, period_seconds=None
):
    """Return F + M d²x/dτ² in eV/Å, with x in Å, masses in u, and T in K.

    Columns are mobile Cartesian degrees of freedom. Rows are uniformly
    spaced through a full thermal period, excluding the repeated endpoint.
    """
    constants = importlib.import_module("scipy.constants")

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("expected a positive finite temperature")
    period = (
        constants.hbar / (constants.Boltzmann * temperature)
        if period_seconds is None
        else period_seconds
    )
    # kg Å/s² to eV/Å introduces two angstrom-to-metre factors.
    mass_scale = constants.atomic_mass * 1e-20 / constants.electron_volt
    return periodic_force_residual(
        positions, forces, np.asarray(masses) * mass_scale, period, ring_polymer
    )


def periodic_force_residual(positions, forces, masses, period, ring_polymer=False):
    """Return F + M d²x/dτ² on a complete uniform periodic grid.

    Length, time, force and each Cartesian mass must form a consistent
    unit system. The period is the time around the full closed orbit.
    """
    positions, forces, masses = (
        np.asarray(a, dtype=float) for a in (positions, forces, masses)
    )
    if (
        positions.ndim != 2
        or positions.shape != forces.shape
        or len(positions) < 3
        or masses.shape != (positions.shape[1],)
        or not masses.size
    ):
        raise ValueError(
            "positions, forces, and masses must span the same mobile degrees of freedom"
        )
    if not all(np.isfinite(a).all() for a in (positions, forces, masses)) or np.any(
        masses <= 0
    ):
        raise ValueError("expected finite inputs and positive masses")
    if not np.isfinite(period) or period <= 0:
        raise ValueError("expected a positive finite orbit period")
    omega = 2 * np.pi * np.fft.rfftfreq(len(positions), d=period / len(positions))
    if ring_polymer:
        step = period / len(positions)
        omega = 2 * np.sin(0.5 * omega * step) / step
    accel = np.fft.irfft(
        -(omega[:, None] ** 2) * np.fft.rfft(positions, axis=0), n=len(positions), axis=0
    )
    residual = forces + masses * accel
    if not np.isfinite(residual).all():
        raise ValueError("force residual is not finite")
    return residual


def decompose_fourier_residual(positions, residual, masses):
    """Project a Cartesian force covector onto the orbit tangent and its normal space."""
    coordinates = np.asarray(positions, dtype=float)
    force = np.asarray(residual, dtype=float)
    mass = np.asarray(masses, dtype=float)
    if (
        coordinates.ndim != 2
        or coordinates.shape != force.shape
        or len(coordinates) < 3
        or mass.shape != (coordinates.shape[1],)
        or not np.isfinite(coordinates).all()
        or not np.isfinite(force).all()
        or not np.all(np.isfinite(mass) & (mass > 0))
    ):
        raise ValueError(
            "expected matching finite orbit and force rows and positive masses"
        )

    # Differentiating with respect to phase gives the same unit tangent as time.
    beads = len(coordinates)
    harmonics = np.fft.rfftfreq(beads, d=1 / beads)
    if beads % 2 == 0:
        harmonics[-1] = 0  # The Nyquist cosine has zero slope at every sample.
    spectrum = np.fft.rfft(coordinates - coordinates[0], axis=0)
    velocity = np.fft.irfft(2j * np.pi * harmonics[:, None] * spectrum, n=beads, axis=0)
    root_mass = np.sqrt(mass)
    weighted_velocity = velocity * root_mass
    speed = blue_norm2_rows(weighted_velocity)
    active = speed > np.finfo(float).eps * beads * speed.max()
    tangent = weighted_velocity[active] / speed[active, None]
    weighted_force = force[active] / root_mass
    parallel = (
        np.array([dot2(f, t) for f, t in zip(weighted_force, tangent, strict=True)])[
            :, None
        ]
        * tangent
    )
    normal = weighted_force - parallel

    def components(weighted):
        cartesian = weighted * root_mass
        return {
            "max_eV_per_angstrom": float(np.abs(cartesian).max())
            if cartesian.size
            else None,
            "rms_eV_per_angstrom": float(blue_norm2(cartesian) / np.sqrt(cartesian.size))
            if cartesian.size
            else None,
        }

    force_norm = blue_norm2(weighted_force)
    return {
        "nonzero_velocity_beads": int(active.sum()),
        "zero_velocity_beads": np.flatnonzero(~active).tolist(),
        "tangential": components(parallel),
        "normal": components(normal),
        "normal_fraction_squared_inverse_mass_norm": (
            (blue_norm2(normal) / force_norm) ** 2 if force_norm > 0 else None
        ),
    }


def orbit_extent(positions, masses):
    """Measure the Cartesian diameter in the stored frame and mass metric."""
    xyz = np.asarray(positions, dtype=float)
    mass = np.asarray(masses, dtype=float)
    if xyz.ndim != 3 or len(xyz) < 2 or xyz.shape[1:] != (len(mass), 3):
        raise ValueError(
            "expected at least two molecular geometries and one mass per atom"
        )
    if not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError("expected finite Cartesian positions and positive finite masses")
    unique = np.unique(xyz.reshape(len(xyz), -1), axis=0)
    if len(unique) == 1:
        atom_diameter, weighted_diameter = 0.0, 0.0
    else:
        xyz = unique.reshape(-1, len(mass), 3)
        # A displacement precedes mass weighting so a common origin cancels.
        atom_diameter, weighted_diameter = 0.0, 0.0
        root_mass = np.sqrt(mass)
        for i, point in enumerate(xyz[:-1]):
            lengths = blue_norm2_rows(xyz[i + 1 :] - point)
            atom_diameter = max(atom_diameter, lengths.max())
            weighted_diameter = max(
                weighted_diameter, blue_norm2_rows(lengths * root_mass).max()
            )
    return {
        "distinct_geometries": len(unique),
        "max_atom_excursion_angstrom": float(atom_diameter),
        "mass_weighted_diameter_angstrom_sqrt_u": float(weighted_diameter),
    }


def _factory(spec):
    module_name, separator, name = spec.rpartition(":")
    if not separator or not name:
        raise click.BadParameter("expected module:function or /path/to/file.py:function")
    if module_name.endswith(".py"):
        location = importlib.util.spec_from_file_location(
            "orbit_force_provider", module_name
        )
        if location is None or location.loader is None:
            raise click.BadParameter(f"cannot load {module_name}")
        module = importlib.util.module_from_spec(location)
        location.loader.exec_module(module)
    else:
        module = importlib.import_module(module_name)
    return getattr(module, name)


def eon_orbit_period(frames):
    """Read the common period of a native eOn rate orbit in seconds."""
    from scipy import constants

    lineb = frames[0].metadata.get("lineb")
    if not isinstance(lineb, dict) or lineb.get("beads") != len(frames):
        raise click.UsageError(
            "a force provider is required for a band without a complete eOn rate observation"
        )
    unit_seconds = 1e-10 * np.sqrt(constants.atomic_mass / constants.electron_volt)
    half = lineb.get("half_period")
    if half is not None:
        if not isinstance(half, (float, int)) or not np.isfinite(half) or half <= 0:
            raise click.UsageError("expected a positive finite eOn half-period")
        period = 2 * half * unit_seconds
        period_source = "twice the recorded eOn half-period"
    else:

        def positive_parameter(key: str) -> float:
            value = lineb.get(key)
            if (
                not isinstance(value, (float, int))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise click.UsageError(f"expected positive finite eOn {key}")
            return float(value)

        hbar, kb, temperature = (
            positive_parameter(key) for key in ("hbar", "boltzmann", "temperature")
        )
        period = hbar / (kb * temperature) * unit_seconds
        period_source = "eOn configured hbar, boltzmann and temperature"
    if any(frame.metadata.get("lineb") != lineb for frame in frames):
        raise click.UsageError("all orbit frames must carry the same eOn rate metadata")
    producer = frames[0].metadata.get("orbit_provenance", {}).get("producer", "eOn")
    return period, period_source.replace("eOn", producer)


def observed_eon_forces(frames):
    """Read signed Cartesian forces from the native rate observation on each bead."""
    period, period_source = eon_orbit_period(frames)
    rows = []
    for frame in frames:
        observation = frame.metadata.get("lineb_orbit", {})
        ids = observation.get("mobile_atom_ids", [])
        gradients = np.asarray(observation.get("gradients_eV_per_angstrom"), dtype=float)
        mobile = {
            atom.atom_id: i for i, atom in enumerate(frame.atoms) if not all(atom.fixed)
        }
        if (
            len(ids) != len(mobile)
            or set(ids) != set(mobile)
            or gradients.shape != (len(ids), 3)
            or not np.isfinite(gradients).all()
        ):
            raise click.UsageError(
                "eOn observations must supply one Cartesian gradient per mobile atom ID"
            )
        forces = np.zeros((len(frame.atoms), 3))
        forces[[mobile[atom_id] for atom_id in ids]] = -gradients
        rows.append(forces)
    return np.stack(rows), period, period_source


@click.command()
@click.argument("band", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--provider",
    help="Force provider factory as module:function or file.py:function. Omit to use eOn rate gradients.",
)
@click.option(
    "--options",
    default="{}",
    help="JSON keyword arguments for the force provider factory.",
)
@click.option(
    "--temperature",
    type=float,
    help="Temperature in K when absent from the frame metadata.",
)
@click.option(
    "--tolerance",
    type=click.FloatRange(min=0),
    help="Threshold for the largest residual in eV/Å.",
)
@click.option(
    "--ipi-half-ring",
    is_flag=True,
    help="Reflect a stored i-PI half-ring and use the finite-bead spring force.",
)
@click.option(
    "--atom-pair",
    type=(int, int),
    multiple=True,
    help="Report the minimum and maximum separation in Å for two readcon atom IDs.",
)
@click.option(
    "--compare-discretizations",
    is_flag=True,
    help="Report the Fourier and nearest-neighbour spring residuals using the same physical forces.",
)
@click.option(
    "--decompose-residual",
    is_flag=True,
    help="Project the Fourier residual onto the mass-weighted orbit tangent and normal space.",
)
def main(
    band,
    *,
    provider,
    options,
    temperature,
    tolerance,
    ipi_half_ring,
    atom_pair,
    compare_discretizations,
    decompose_residual,
):
    """Report stationarity and independent validation costs for a readcon BAND.

    Each frame supplies tau_over_beta, atom IDs, masses and fixed components.
    Coordinates must be continuous across the period. The factory receives
    the band path and returns an object whose cartesian_forces(frame) gives
    an (atoms, 3) array in eV/Å. Its optional result_counts() returns the
    provider's cumulative computed and served geometry counts.
    """
    readcon = importlib.import_module("readcon")

    frames = list(readcon.iter_con(str(band)))
    if ipi_half_ring:
        frames.sort(key=lambda f: int(f.metadata["neb_bead"]))
        for i, frame in enumerate(frames):
            ledger = frame.metadata.get("evaluation_counts", {})
            if (
                frame.metadata["neb_bead"] != i
                or ledger.get("mode") != "rate"
                or ledger.get("stored_beads") != len(frames)
                or len(frames) < 2
            ):
                raise click.UsageError(
                    "expected the ordered beads of one i-PI rate half-ring"
                )
    else:
        if len(frames) < 3:
            raise click.UsageError("expected at least three beads spanning a full period")
        frames.sort(key=lambda f: float(f.metadata["tau_over_beta"]))
        phase = np.array([f.metadata["tau_over_beta"] for f in frames], dtype=float)
        if not (
            np.all((0 <= phase) & (phase < 1))
            and np.allclose(
                np.diff(np.r_[phase, phase[0] + 1]), 1 / len(frames), atol=1e-12, rtol=0
            )
        ):
            raise click.UsageError(
                "tau_over_beta must cover a full, evenly spaced period"
            )
    templ = frames[0]
    if temperature is None:
        temperature = templ.metadata.get("temperature_K")
    try:
        temperature = float(temperature)
    except (TypeError, ValueError):
        temperature = None
    if (
        temperature is None
        or not np.isfinite(temperature)
        or any(
            not np.isclose(
                float(f.metadata.get("temperature_K", temperature)),
                temperature,
                rtol=1e-12,
                atol=0,
            )
            for f in frames
        )
    ):
        raise click.UsageError("supply a temperature consistent with the orbit metadata")

    def identity(frame):
        return [(a.atom_id, a.symbol, a.mass, tuple(a.fixed)) for a in frame.atoms]

    atoms = identity(templ)
    if any(
        identity(f) != atoms
        or not _same_values(f.cell, templ.cell)
        or not _same_values(f.angles, templ.angles)
        for f in frames
    ):
        raise click.UsageError(
            "atom identities, masses, fixed masks and cell must agree across beads"
        )
    mobile = ~np.array([a.fixed for a in templ.atoms], dtype=bool)
    xyz = np.stack([f.xyz for f in frames])
    if not np.all(xyz[:, ~mobile] == xyz[0, ~mobile]):
        raise click.UsageError("fixed coordinates vary along the orbit")
    masses = np.broadcast_to(
        np.array([a.mass for a in templ.atoms])[:, None], mobile.shape
    )[mobile]
    pair_distances = []
    atom_ids = [a.atom_id for a in templ.atoms]
    for first, second in atom_pair:
        if first == second or atom_ids.count(first) != 1 or atom_ids.count(second) != 1:
            raise click.UsageError(
                "each pair requires two distinct, unique atom IDs in the band"
            )
        distances = blue_norm2_rows(
            xyz[:, atom_ids.index(first)] - xyz[:, atom_ids.index(second)]
        )
        pair_distances.append(
            {
                "atom_ids": [first, second],
                "min_angstrom": float(distances.min()),
                "max_angstrom": float(distances.max()),
            }
        )
    extent = orbit_extent(xyz, [a.mass for a in templ.atoms])
    period = None
    if provider is None:
        if ipi_half_ring or json.loads(options):
            raise click.UsageError(
                "a force provider is required for i-PI half-rings or provider options"
            )
        forces, period, period_source = observed_eon_forces(frames)
        producer = frames[0].metadata.get("orbit_provenance", {}).get("producer", "eOn")
        work = {
            "scope": "validation",
            "geometry_requests": 0,
            "observed_beads": len(frames),
            "provider": f"{producer} lineb_orbit gradients",
            "provider_results": None,
        }
    else:
        if not ipi_half_ring and "lineb" in templ.metadata:
            period, period_source = eon_orbit_period(frames)
        evaluator = _factory(provider)(band, **json.loads(options))
        read_counts = getattr(evaluator, "result_counts", lambda: None)
        before = read_counts()
        forces = np.stack([evaluator.cartesian_forces(f) for f in frames])
        after = read_counts()
        counts = None
        if before is not None and after is not None:
            counts = {k: after[k] - before[k] for k in ("computed", "served")}
        work = {
            "scope": "validation",
            "geometry_requests": len(frames),
            "provider": getattr(evaluator, "provider_name", provider),
            "provider_results": counts,
        }
    if forces.shape != xyz.shape:
        raise ValueError("provider must return one Cartesian force vector per atom")
    if ipi_half_ring:
        xyz = np.concatenate((xyz, xyz[::-1]))
        forces = np.concatenate((forces, forces[::-1]))
    finite_bead = ipi_half_ring or period is not None
    residual = euclidean_force_residual(
        xyz[:, mobile],
        forces[:, mobile],
        masses,
        temperature,
        ring_polymer=finite_bead,
        period_seconds=period,
    )
    largest = float(np.max(np.abs(residual)))
    result = {
        "temperature_K": temperature,
        "beads": len(xyz),
        "discretization": "ring_polymer" if finite_bead else "spectral",
        "mobile_coordinates": int(mobile.sum()),
        "geometry_extent": extent,
        "pair_distances": pair_distances,
        "max_residual_eV_per_angstrom": largest,
        "rms_residual_eV_per_angstrom": float(
            blue_norm2(residual) / np.sqrt(residual.size)
        ),
        "evaluation_counts": work,
    }
    if period is not None:
        result["period_seconds"] = period
        result["period_source"] = period_source
    if compare_discretizations:
        other = euclidean_force_residual(
            xyz[:, mobile],
            forces[:, mobile],
            masses,
            temperature,
            ring_polymer=not finite_bead,
            period_seconds=period,
        )
        result["discretization_comparison"] = {
            result["discretization"]: {
                "max_eV_per_angstrom": largest,
                "rms_eV_per_angstrom": result["rms_residual_eV_per_angstrom"],
            },
            "spectral" if finite_bead else "ring_polymer": {
                "max_eV_per_angstrom": float(np.max(np.abs(other))),
                "rms_eV_per_angstrom": float(blue_norm2(other) / np.sqrt(other.size)),
            },
        }
    if decompose_residual:
        spectral = residual
        if finite_bead:
            spectral = (
                other
                if compare_discretizations
                else euclidean_force_residual(
                    xyz[:, mobile],
                    forces[:, mobile],
                    masses,
                    temperature,
                    period_seconds=period,
                )
            )
        decomposition = decompose_fourier_residual(xyz[:, mobile], spectral, masses)
        decomposition["orbit_sha256"] = sha256_file(band)
        result["fourier_residual_decomposition"] = decomposition
    if tolerance is not None:
        result.update(
            tolerance_eV_per_angstrom=tolerance, within_tolerance=largest <= tolerance
        )
        for metrics in result.get("discretization_comparison", {}).values():
            metrics["within_tolerance"] = metrics["max_eV_per_angstrom"] <= tolerance
    click.echo(json.dumps(result, allow_nan=False, default=_json_default))


if __name__ == "__main__":
    main()
