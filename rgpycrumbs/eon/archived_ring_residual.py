"""Check the finite-bead force residual against archived Cartesian gradients."""

# /// script
# requires-python = ">=3.11"
# dependencies = ["rgpycrumbs", "click", "numpy", "rgsafemath>=0.7", "scipy"]
# [tool.uv.sources]
# rgpycrumbs = { git = "https://github.com/HaoZeke/rgpycrumbs", rev = "0eb0a3b6e061d10ccacab706ffa342a006566c54" }
# ///

import json
from pathlib import Path

import click
import numpy as np
from rgsafemath import blue_norm2, dot2
from scipy import constants

from rgpycrumbs.eon.orbit_residual import euclidean_force_residual


def matched_gradients(beads, journals):
    """Prefer exact coordinates, accepting a unique nine-decimal match otherwise."""
    size = beads.shape[1] * 3
    exact = {}
    rounded = {}
    for journal in journals:
        with journal.open() as stream:
            for line_number, line in enumerate(stream, 1):
                row = json.loads(line)
                xyz, gradient = (
                    np.asarray(row[field], dtype=float).ravel()
                    for field in ("positions_angstrom", "gradient_eV_per_angstrom")
                )
                if any(
                    v.size != size or not np.isfinite(v).all() for v in (xyz, gradient)
                ):
                    raise ValueError(
                        f"invalid Cartesian record at {journal}:{line_number}"
                    )
                pos = tuple(xyz)
                if pos in exact:
                    if not np.array_equal(exact[pos], gradient):
                        raise ValueError(
                            f"inconsistent gradients at {journal}:{line_number}"
                        )
                    continue
                exact[pos] = gradient
                rounded.setdefault(tuple(np.round(xyz, 9)), []).append(pos)
    measurements = []
    fallback = 0
    for index, bead in enumerate(beads):
        xyz = bead.ravel()
        pos = tuple(xyz)
        if pos not in exact:
            matches = rounded.get(tuple(np.round(xyz, 9)), ())
            if len(matches) != 1:
                raise ValueError(
                    f"bead {index} has {len(matches)} rounded matches; expected one"
                )
            pos = matches[0]
            fallback += 1
        measurements.append(exact[pos])
    return np.asarray(measurements).reshape(beads.shape), fallback


def archived_ring_report(level, beads, masses, journals):
    """Report forces at stored bead coordinates without evaluating the potential."""
    beads = np.asarray(beads, dtype=float)
    masses = np.asarray(masses, dtype=float)
    if (
        masses.ndim != 1
        or not masses.size
        or not np.all(np.isfinite(masses) & (masses > 0))
    ):
        raise ValueError("expected finite, positive atomic masses")
    if beads.ndim == 2 and beads.shape[1] == 3 * len(masses):
        beads = beads.reshape(-1, len(masses), 3)
    if beads.ndim != 3 or beads.shape[1:] != (len(masses), 3):
        raise ValueError("each bead must have three Cartesian coordinates per atom")
    temperature = float(level["temperature"])
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("expected a positive finite temperature")
    period = (level.get("rate") or {}).get("period")
    source = "rate.period"
    if period is None:
        period = level.get("full_period")
        source = "full_period"
    if period is None:
        seconds = constants.hbar / (constants.Boltzmann * temperature)
        source = "temperature"
    else:
        seconds = (
            period * 1e-10 * np.sqrt(constants.atomic_mass / constants.electron_volt)
        )
    gradients, fallback = matched_gradients(beads, journals)
    force = euclidean_force_residual(
        beads.reshape(len(beads), -1),
        -gradients.reshape(len(beads), -1),
        np.repeat(masses, 3),
        temperature,
        ring_polymer=True,
        period_seconds=seconds,
    ).reshape(beads.shape)
    worst = np.unravel_index(np.argmax(abs(force)), force.shape)
    turning = force[0] / np.sqrt(masses)[:, None]
    slope = gradients[0] / np.sqrt(masses)[:, None]
    norm = blue_norm2(slope)
    parallel_ratio = perpendicular_ratio = None
    if norm > 0:
        unit = slope / norm
        parallel = dot2(turning, unit)
        parallel_ratio = float(parallel / norm)
        perpendicular_ratio = float(blue_norm2(turning - parallel * unit) / norm)
    return {
        "temperature_K": temperature,
        "beads": len(beads),
        "period_seconds": seconds,
        "period_source": source,
        "max_force_eV_per_angstrom": float(abs(force).max()),
        "rms_force_eV_per_angstrom": float(blue_norm2(force) / np.sqrt(force.size)),
        "max_force_bead": int(worst[0]),
        "max_force_atom": int(worst[1]),
        "turning_bead_perpendicular_over_gradient": perpendicular_ratio,
        "turning_bead_parallel_over_gradient": parallel_ratio,
        "coordinate_matches": {"exact": len(beads) - fallback, "rounded": fallback},
    }


@click.command()
@click.argument("levels", type=click.Path(exists=True, path_type=Path))
@click.argument("beads", type=click.Path(exists=True, path_type=Path))
@click.argument(
    "evaluations", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path)
)
@click.option(
    "--mep",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Path JSON containing atomic masses in u.",
)
@click.option(
    "--index",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Zero-based level index.",
)
def main(levels, beads, evaluations, mep, index):
    """Read LEVELS JSONL, a Cartesian BEADS JSON array and gradient EVALUATIONS JSONL."""
    try:
        with levels.open() as stream:
            level = next(
                (json.loads(line) for n, line in enumerate(stream) if n == index), None
            )
        if level is None:
            raise ValueError(f"level {index} is absent from {levels}")
        report = archived_ring_report(
            level,
            json.loads(beads.read_text()),
            json.loads(mep.read_text())["masses"],
            evaluations,
        )
    except (KeyError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
