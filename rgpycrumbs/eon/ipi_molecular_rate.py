"""Combine native i-PI partition reports into a single-path molecular rate."""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "rgpycrumbs>=1.18.1,<2",
#   "ase",
#   "click",
#   "defusedxml",
#   "numpy",
#   "readcon",
# ]
# ///

import hashlib
import json
import re
from pathlib import Path

import click
import numpy as np

from rgpycrumbs._aux import sha256_file
from rgpycrumbs._constants import BOLTZMANN, HARTREE, PLANCK
from rgpycrumbs._numerics import (
    blue_norm2,
    exp_certified,
    ln_certified,
    ln_certified_slice,
    repro_sum,
)
from rgpycrumbs.kinetics import log_finite_bead_partition, log_inertia_det


def fields(lines, heading):
    for index, line in enumerate(lines):
        if heading in line:
            values = re.split(r"[|()\s]+", lines[index + 1].strip())
            values = [complex(v) for v in values if v]
            if any(v.imag != 0 or not np.isfinite(v.real) for v in values):
                raise ValueError("partition factors must be finite and real")
            return [v.real for v in values]
    raise ValueError(f"missing i-PI partition table {heading}")


def report_value(pattern, text, field):
    match = re.search(pattern, text)
    if match is None:
        raise ValueError(f"missing i-PI {field}")
    return match[1]


def molecular_rate(minimum, orbit):
    """Use the native log(Qvib*N) convention with a shared reactant energy zero."""
    rlines, ilines = minimum.splitlines(), orbit.splitlines()
    rtemp, itemp = [
        float(report_value(r"Temperature:\s+([\d.eE+-]+) K", text, "temperature"))
        for text in (minimum, orbit)
    ]
    nbeads = int(
        report_value(r"Instanton rate\. Nbeads (\d+)", orbit, "orbit bead count")
    )
    nreact = int(
        report_value(r"Reactants\. Nbeads (\d+)", minimum, "reactant bead count")
    )
    if nreact != nbeads or not np.isclose(rtemp, itemp, rtol=1e-12) or itemp <= 0:
        raise ValueError(
            "reactant and orbit require matching temperature and full ring size"
        )
    for text in (minimum, orbit):
        if not re.search(r"ASR:\s+poly\b", text):
            raise ValueError("expected a nonlinear freely rotating molecular system")
    if "Overwriting energy shift with the provided values" not in orbit:
        raise ValueError(
            "instanton postprocessing must use the reactant electronic energy"
        )
    qt_r, qr_r, qv_r = fields(rlines, "Qtras(bohr^-3)")
    _, bn_n, qt_i, qr_i, qv_i, action, _, _ = fields(ilines, "log(Qvib*N)")
    if min(bn_n, qt_i, qr_i, qt_r, qr_r) <= 0:
        raise ValueError("the path norm and partition factors must be positive")
    kt = BOLTZMANN * itemp
    log = repro_sum(
        [
            ln_certified(kt / PLANCK),
            0.5 * ln_certified(2 * np.pi * bn_n * kt / HARTREE),
            ln_certified(qt_i / qt_r),
            ln_certified(qr_i / qr_r),
            qv_i,
            -qv_r,
            -action,
        ]
    )
    return {
        "temperature_K": itemp,
        "beads": nbeads,
        "path_degeneracy": 1,
        "action_over_hbar": action,
        "BN_times_N_atomic_units": bn_n,
        "rotational_ratio": qr_i / qr_r,
        "translational_ratio": qt_i / qt_r,
        "log_Qvib_instanton_native": qv_i,
        "log_Qvib_reactant": qv_r,
        "ln_rate_per_s": float(log),
        "log10_rate_per_s": float(log / ln_certified(10.0)),
        "source_precision": "native i-PI partition tables (three decimal places)",
    }


# i-PI 3.3.1 UnitMap (atomic units) and instanton_postproc.save_frequencies.
IPI_UNITS = {
    "kelvin": 3.1668152e-6,
    "hertz": 1.5198298e-16,
    "hz_per_cm": 3e10,
    "angstrom": 1.8897261,
    "dalton": 1822.8885,
    "electronvolt": 0.036749326,
}


def fluctuation_partition(frequencies, size, beads, beta):
    """Recover the native nonlinear-molecule fluctuation product from freq.dat."""
    modes = np.asarray(frequencies)
    if (
        size < 9
        or modes.shape != (size,)
        or not np.isfinite(modes).all()
        or np.any(modes[:6] != 0)
    ):
        raise ValueError(
            "expected six leading rigid zeros in the full instanton frequency spectrum"
        )
    active = modes[6:]
    if active[0] >= 0 or np.any(np.diff(active) < 0) or np.any(active[2:] <= 0):
        raise ValueError(
            "expected one retained unstable mode and positive retained vibrations"
        )
    # The native rate removes d[1], the imaginary-time translation, after rigid modes.
    retained = np.abs(np.delete(active, 1)) * IPI_UNITS["hertz"] * IPI_UNITS["hz_per_cm"]
    return (
        -repro_sum(ln_certified_slice((beta / beads) * retained))
        + 7 * ln_certified(beads),
        active[0],
        active[1],
    )


def reconstruct(
    case, summary, reactant_report, instanton_report, comparison_observations=None
):
    """Rebuild rate factors from the measured half ring, energies and native spectra."""
    import readcon
    from ase.io import read
    from defusedxml import ElementTree

    native = case / "native"
    files = {
        "orbit": case / "ring.con",
        "observations": case / "validation-gradients.jsonl",
        "parameters": native / "parameters.json",
        "minimum": native / "minimum.xyz",
        "reactant_input": native / "reactant.xml",
        "reactant_eigenvalues": native / "reactant/eigenvalues_reactant.dat",
        "instanton_frequencies": native / "instanton/freq.dat",
    }
    params = json.loads(files["parameters"].read_text())
    p, temperature = summary["beads"], summary["temperature_K"]
    if (
        params["beads"] != p
        or params["path_degeneracy"] != 1
        or not np.isclose(params["temperature_K"], temperature, rtol=1e-12, atol=0)
    ):
        raise ValueError(
            "raw inputs disagree with the native temperature, bead count or degeneracy"
        )
    frames = sorted(
        readcon.iter_con(str(files["orbit"])), key=lambda f: f.metadata["neb_bead"]
    )
    if (
        p < 4
        or 2 * len(frames) != p
        or [f.metadata["neb_bead"] for f in frames] != list(range(len(frames)))
    ):
        raise ValueError("expected a complete numbered i-PI half ring")
    if (
        "evaluation_counts" in params
        and frames[0].metadata.get("evaluation_counts") != params["evaluation_counts"]
    ):
        raise ValueError("native partition input and half-ring evaluation ledgers differ")
    reference = params["energy_reference_eV"]
    signature = [(a.atom_id, a.symbol, a.mass) for a in frames[0].atoms]
    masses = np.asarray([a[2] for a in signature])
    if len({a[0] for a in signature}) != len(signature) or not np.all(
        np.isfinite(masses) & (masses > 0)
    ):
        raise ValueError("expected unique atom IDs and positive finite masses")
    for frame in frames:
        if (
            [(a.atom_id, a.symbol, a.mass) for a in frame.atoms] != signature
            or any(any(a.fixed) for a in frame.atoms)
            or not np.isclose(
                frame.metadata["temperature_K"], temperature, rtol=1e-12, atol=0
            )
        ):
            raise ValueError(
                "inconsistent atom identities, constraints or temperature in half ring"
            )
        units = frame.metadata.get("units", {})
        if units.get("length") != "angstrom" or units.get("mass") != "amu":
            raise ValueError(
                "expected Cartesian coordinates in angstrom and masses in amu"
            )
    minimum = read(files["minimum"])
    mass_input = ElementTree.parse(files["reactant_input"]).find(".//initialize/masses")
    if (
        mass_input is None
        or mass_input.text is None
        or mass_input.get("units") != "dalton"
        or minimum.get_chemical_symbols() != [a[1] for a in signature]
    ):
        raise ValueError(
            "reactant geometry and masses must describe the ring species in order"
        )
    minimum_masses = np.asarray(json.loads(mass_input.text))
    if minimum_masses.shape != masses.shape or not np.allclose(
        minimum_masses, masses, atol=1e-7, rtol=0
    ):
        raise ValueError("reactant and orbit isotope masses differ")
    half = np.stack([f.xyz for f in frames])
    with files["observations"].open() as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != len(half):
        raise ValueError("expected one energy observation per half-ring bead")
    source = (
        params.get("evaluation_counts", {}).get("input_seed", {}).get("surface_sha256")
    )
    observed_sources = {r.get("surface_sha256") for r in rows}
    if len(observed_sources) > 1 or (source is not None and observed_sources != {source}):
        raise ValueError("validation observations disagree on the electronic surface")
    for i, row in enumerate(rows):
        if row["atomic_numbers"] != minimum.numbers.tolist():
            raise ValueError(
                "validation observations use different atom species or order"
            )
        measured = np.asarray(row["positions_angstrom"]).reshape(half[i].shape)
        if not np.allclose(measured, half[i], atol=1e-8, rtol=0):
            raise ValueError(f"validation observation does not match half-ring bead {i}")
    energies = np.asarray([row["energy_eV"] for row in rows])
    if not np.isfinite(energies).all() or not np.isfinite(reference):
        raise ValueError("nonfinite energy observation or electronic reference")

    beta = 1 / (temperature * IPI_UNITS["kelvin"])
    ring = np.concatenate((half, half[::-1]))
    dx = ring - np.roll(ring, 1, axis=0)
    bn = (
        p
        * np.einsum("bij,i,bij->", dx, masses, dx)
        * IPI_UNITS["angstrom"] ** 2
        * IPI_UNITS["dalton"]
    )
    if not np.isfinite(bn) or bn <= 0:
        raise ValueError("expected a finite noncollapsed orbit")
    rotation = 0.5 * (
        log_inertia_det(ring, masses) - log_inertia_det(minimum.positions, masses)
    )
    eig = np.loadtxt(files["reactant_eigenvalues"])
    if (
        eig.shape != (3 * len(masses),)
        or not np.isfinite(eig).all()
        or (eig == 0).sum() != 6
        or (eig < 0).any()
    ):
        raise ValueError(
            "reactant spectrum must have six rigid zeros and positive internal modes"
        )
    # An eigenvalue is a squared frequency in atomic units, where hbar is one.
    q_reactant = log_finite_bead_partition(beta * np.sqrt(eig[eig > 0]), p)
    q_orbit, unstable, removed = fluctuation_partition(
        np.loadtxt(files["instanton_frequencies"]), ring.size, p, beta
    )
    potential_action = beta * IPI_UNITS["electronvolt"] * np.mean(energies - reference)
    spring_action = bn / (2 * beta)
    kt = temperature * BOLTZMANN
    # Use the conversion of the reported atomic path norm in the table normalizer.
    kelvin_au = kt / HARTREE
    log_rate = repro_sum(
        [
            ln_certified(kt / PLANCK),
            0.5 * ln_certified(2 * np.pi * bn * kelvin_au),
            rotation,
            q_orbit,
            -q_reactant,
            -potential_action,
            -spring_action,
        ]
    )
    printed = re.search(
        r"(?im)^\s*Deleted frequency:\s*([+-]?[\d.]+)\s+cm\^-1", instanton_report
    )
    if printed and not np.isclose(float(printed[1]), removed, rtol=0, atol=0.000500001):
        raise ValueError(
            "native deleted frequency differs from the signed phase mode in freq.dat"
        )
    kbt_eV = 1 / (beta * IPI_UNITS["electronvolt"])
    tunneling_energy_shift = kbt_eV * (potential_action - spring_action)
    raw = {
        "beads": p,
        "temperature_K": temperature,
        "negative_frequency_cm1": float(unstable),
        "time_translation_cm1": float(removed),
        "retained_unstable_mode_count": 1,
        "printed_deleted_frequency_cm1": float(printed[1]) if printed else None,
        "positive_reactant_modes": int((eig > 0).sum()),
        "BN_times_N_atomic_units": bn,
        "rotational_ratio": exp_certified(rotation),
        "translational_ratio": 1.0,
        "log_Qvib_instanton_native": q_orbit,
        "log_Qvib_reactant": q_reactant,
        "potential_action_over_hbar": potential_action,
        "spring_action_over_hbar": spring_action,
        "action_over_hbar": potential_action + spring_action,
        "finite_bead_tunneling_energy": {
            "estimator": "fixed-orbit beta derivative of the dimensionless discrete action",
            "energy_reference_eV": reference,
            "kBT_eV": kbt_eV,
            "energy_minus_reference_eV": tunneling_energy_shift,
            "energy_eV": reference + tunneling_energy_shift,
            "additional_surface_requests": 0,
        },
        "ln_rate_per_s": log_rate,
        "log10_rate_per_s": log_rate / ln_certified(10.0),
    }
    if comparison_observations is not None:
        data = comparison_observations.read_bytes()
        other = [json.loads(line) for line in data.splitlines()]
        if len(other) != len(rows):
            raise ValueError("expected one comparison observation per half-ring bead")
        gradient_changes = []
        energy_changes = []
        for bead, (baseline, measured) in enumerate(zip(rows, other, strict=True)):
            shape = (len(baseline["atomic_numbers"]), 3)
            if measured["atomic_numbers"] != baseline[
                "atomic_numbers"
            ] or not np.array_equal(
                np.asarray(baseline["positions_angstrom"]).reshape(shape),
                np.asarray(measured["positions_angstrom"]).reshape(shape),
            ):
                raise ValueError(f"comparison geometry or species differ at bead {bead}")
            g = [
                np.asarray(obs["gradient_eV_per_angstrom"], dtype=float).reshape(shape)
                for obs in (baseline, measured)
            ]
            gradient_changes.append(g[1] - g[0])
            energy_changes.append(measured["energy_eV"] - baseline["energy_eV"])
        de = np.asarray(energy_changes)
        dg = np.asarray(gradient_changes)
        if not np.all(np.isfinite(de)) or not np.all(np.isfinite(dg)):
            raise ValueError("nonfinite comparison energy or gradient")
        raw["fixed_orbit_surface_comparison"] = {
            "observations_sha256": hashlib.sha256(data).hexdigest(),
            "half_ring_observations": len(other),
            "comparison_minus_native_energy_eV_min": de.min(),
            "comparison_minus_native_energy_eV_max": de.max(),
            "comparison_minus_native_energy_eV_mean": de.mean(),
            "gradient_difference_max_eV_per_angstrom": np.abs(dg).max(),
            "gradient_difference_rms_eV_per_angstrom": blue_norm2(dg) / np.sqrt(dg.size),
            "finite_bead_tunneling_energy_eV": reference
            + tunneling_energy_shift
            + de.mean(),
            "additional_surface_requests": 0,
        }
    raw["raw_minus_native"] = {
        k: raw[k] - v
        for k, v in summary.items()
        if k in raw and k not in {"beads", "temperature_K"}
    }
    _, _, _, _, _, _, s1, s2 = fields(instanton_report.splitlines(), "log(Qvib*N)")
    raw["raw_minus_native"].update(
        potential_action_over_hbar=potential_action - s1,
        spring_action_over_hbar=spring_action - s2,
    )
    # Each factor in the native partition tables is rounded to three decimal places.
    half_digit = 0.0005
    qt_r, qr_r, _ = fields(reactant_report.splitlines(), "Qtras(bohr^-3)")
    _, bn_tab, qt_i, qr_i, _, _, _, _ = fields(
        instanton_report.splitlines(), "log(Qvib*N)"
    )
    intervals = {}
    for key, rounded in (
        ("action_over_hbar", summary["action_over_hbar"]),
        ("BN_times_N_atomic_units", bn_tab),
        ("log_Qvib_instanton_native", summary["log_Qvib_instanton_native"]),
        ("log_Qvib_reactant", summary["log_Qvib_reactant"]),
        ("potential_action_over_hbar", s1),
        ("spring_action_over_hbar", s2),
    ):
        intervals[key] = (rounded - half_digit, rounded + half_digit)
    for key, numerator, denominator in (
        ("rotational_ratio", qr_i, qr_r),
        ("translational_ratio", qt_i, qt_r),
    ):
        intervals[key] = (
            (numerator - half_digit) / (denominator + half_digit),
            (numerator + half_digit) / (denominator - half_digit),
        )
    # Bound the final log rate by propagating the monotonic dependence on each printed factor.
    bounds = []
    ln10 = ln_certified(10.0)
    for direction in (0, 1):
        log_bound = repro_sum(
            [
                ln_certified(kt / PLANCK),
                0.5
                * ln_certified(
                    2 * np.pi * (bn_tab + (2 * direction - 1) * half_digit) * kelvin_au
                ),
                ln_certified(intervals["rotational_ratio"][direction]),
                ln_certified(intervals["translational_ratio"][direction]),
                intervals["log_Qvib_instanton_native"][direction],
                -intervals["log_Qvib_reactant"][1 - direction],
                -intervals["action_over_hbar"][1 - direction],
            ]
        )
        bounds.append(float(log_bound / ln10))
    intervals["log10_rate_per_s"] = bounds
    raw["native_rounding"] = {
        k: {"lower": lo, "upper": hi, "within": bool(lo <= raw[k] <= hi)}
        for k, (lo, hi) in intervals.items()
    }
    raw["evaluation_counts"] = {
        "scope": "raw rate reconstruction",
        "additional_surface_requests": 0,
        "independently_observed_energies": len(energies),
    }
    raw["surface_sha256"] = observed_sources.pop()
    raw["input_sha256"] = {name: sha256_file(path) for name, path in files.items()}
    raw["input_sha256"].update(
        reactant_table=hashlib.sha256(reactant_report.encode()).hexdigest(),
        instanton_table=hashlib.sha256(instanton_report.encode()).hexdigest(),
    )
    raw["native_units"] = {
        "source": "i-PI 3.3.1 UnitMap and instanton_postproc.save_frequencies",
        **IPI_UNITS,
    }
    return raw


def attach_phase_evidence(raw, case, evidence_path):
    """Bind independent eigenvectors to the native rate inputs by content."""
    data = evidence_path.read_bytes()
    proof = json.loads(data)
    checkpoint_hash = sha256_file(case / "RESTART")
    if (
        proof["checkpoint_sha256"] != checkpoint_hash
        or proof["native_report_sha256"] != raw["input_sha256"]["instanton_table"]
        or proof["native_frequencies_sha256"]
        != raw["input_sha256"]["instanton_frequencies"]
        or proof["beads"] != raw["beads"]
        or not np.isclose(
            proof["temperature_K"], raw["temperature_K"], rtol=1e-12, atol=0
        )
        or proof["native_deleted_index"] != 1
        or proof["native_deleted_frequency_cm_inverse"] != raw["time_translation_cm1"]
        or proof["reaction_mode_frequency_cm_inverse"] != raw["negative_frequency_cm1"]
        or proof["negative_modes_after_native_deletion"]
        != raw["retained_unstable_mode_count"]
    ):
        raise ValueError("phase evidence disagrees with the raw checkpoint or spectrum")
    for label in (
        "native_deleted_tangent_overlap",
        "largest_tangent_overlap",
        "reaction_mode_tangent_overlap",
    ):
        overlap = proof[label]
        if not 0 <= overlap <= 1.0 + 32 * np.finfo(float).eps:
            raise ValueError(f"expected a finite absolute normalized overlap in {label}")
    raw["phase_evidence"] = {
        **proof,
        "deleted_mode_has_largest_tangent_overlap": proof["native_deleted_index"]
        == proof["largest_tangent_overlap_index"],
        "deleted_tangent_overlap_squared": proof["native_deleted_tangent_overlap"] ** 2,
    }
    raw["input_sha256"].update(
        checkpoint=checkpoint_hash, phase_evidence=hashlib.sha256(data).hexdigest()
    )


@click.command()
@click.argument("reactant", type=click.Path(exists=True, path_type=Path))
@click.argument("instanton", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--raw-case",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Reconstruct the prefactor and action from this half-ring archive.",
)
@click.option(
    "--check-native-rounding",
    is_flag=True,
    help="Require every reconstructed factor to agree with the precision of the native tables.",
)
@click.option(
    "--phase-evidence",
    type=click.Path(exists=True, path_type=Path),
    help="Bind an independent ipi-phase-mode report for the raw case RESTART.",
)
@click.option(
    "--comparison-observations",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Compare energies and gradients from another surface on the identical half ring.",
)
def main(
    reactant,
    instanton,
    raw_case,
    check_native_rounding,
    phase_evidence,
    comparison_observations,
):
    """Read native i-PI REACTANT and INSTANTON postprocessor reports."""
    if comparison_observations and raw_case is None:
        raise click.UsageError("--comparison-observations requires --raw-case")
    if phase_evidence and raw_case is None:
        raise click.UsageError("--phase-evidence requires --raw-case")
    if check_native_rounding and raw_case is None:
        raise click.UsageError("--check-native-rounding requires --raw-case")
    minimum, path = reactant.read_text(), instanton.read_text()
    result = molecular_rate(minimum, path)
    if raw_case is not None:
        result["raw_reconstruction"] = reconstruct(
            raw_case, result, minimum, path, comparison_observations
        )
        if phase_evidence:
            attach_phase_evidence(result["raw_reconstruction"], raw_case, phase_evidence)
    click.echo(json.dumps(result, allow_nan=False))
    if check_native_rounding:
        failed = [
            k
            for k, v in result["raw_reconstruction"]["native_rounding"].items()
            if not v["within"]
        ]
        if failed:
            raise click.ClickException(
                "outside native rounding intervals: " + ", ".join(failed)
            )


if __name__ == "__main__":
    main()
