"""Retained single-point xTB diagnostics for molecular figures."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def single_point(
    atoms,
    directory,
    *,
    charge,
    multiplicity,
    executable="xtb",
    timeout=180,
    density=True,
    max_scc_iterations=2000,
    broydamp=0.4,
):
    """Evaluate the supplied geometry without optimizing or changing its spin."""
    import io  # noqa: PLC0415

    from ase.io import write  # noqa: PLC0415

    if (
        isinstance(charge, bool)
        or isinstance(multiplicity, bool)
        or not isinstance(charge, int)
        or not isinstance(multiplicity, int)
        or multiplicity < 1
    ):
        raise ValueError(
            "Charge and multiplicity must be integers; multiplicity is positive"
        )
    if atoms.pbc.any():
        raise ValueError("This molecular xTB diagnostic requires nonperiodic coordinates")
    nelectrons = int(atoms.numbers.sum()) - charge
    unpaired = multiplicity - 1
    if unpaired > nelectrons or (nelectrons - unpaired) % 2:
        raise ValueError("Charge and multiplicity disagree with the electron count")
    stream = io.StringIO()
    write(stream, atoms, format="xyz")
    geometry = stream.getvalue()
    settings = {
        "geometry_sha256": hashlib.sha256(geometry.encode()).hexdigest(),
        "charge": charge,
        "multiplicity": multiplicity,
        "gfn": 2,
        "density": density,
        "max_scc_iterations": max_scc_iterations,
        "broydamp": broydamp,
        "cube_step_bohr": 0.3,
        "cube_density_matrix_threshold": 0.0,
    }
    if max_scc_iterations < 1 or not 0 < broydamp < 1:
        raise ValueError(
            "SCC iterations must be positive and damping must lie between zero and one"
        )
    directory = Path(directory)
    record = directory / "properties.json"
    if record.exists():
        return _retained(directory, settings)
    binary = shutil.which(executable)
    if binary is None:
        raise FileNotFoundError(f"xTB executable not found: {executable}")
    # The calculation runs in a private sibling and is renamed into place
    # with its record, so an interrupted or failed run never leaves a
    # directory that later calls would take for a finished one.
    directory.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    (work / "geometry.xyz").write_text(geometry)
    control = f"$scc\n  iterations={max_scc_iterations}\n  broydamp={broydamp}\n$write\n  wiberg=true\n"
    if density:
        control += "  density=true\n$cube\n  step=0.3\n  pthr=0.0\n"
    (work / "xtb.inp").write_text(control + "$end\n")
    command = [
        binary,
        "geometry.xyz",
        "--gfn",
        "2",
        "--chrg",
        str(charge),
        "--uhf",
        str(unpaired),
        "--sp",
        "--wbo",
        "--input",
        "xtb.inp",
    ]
    version = subprocess.run(  # noqa: S603
        [binary, "--version"], capture_output=True, text=True, check=True, timeout=20
    )
    with (work / "xtb.log").open("w") as log:
        process = subprocess.run(  # noqa: S603
            command,
            cwd=work,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    if process.returncode:
        raise RuntimeError(f"xTB exited {process.returncode}; see {work / 'xtb.log'}")
    names = ["geometry.xyz", "xtb.inp", "xtb.log", "wbo"] + (
        ["density.cub"] if density else []
    )
    result = {
        "settings": settings,
        "argv": command,
        "returncode": process.returncode,
        "version": version.stdout + version.stderr,
        "executable_sha256": sha256(binary),
        "files": {name: sha256(work / name) for name in names},
    }
    (work / record.name).write_text(json.dumps(result, indent=2) + "\n")
    if directory.exists() and not record.exists():
        # Left by an interrupted run of an earlier version, which wrote in
        # place: keep it for inspection instead of deleting it.
        directory.rename(directory.with_name(f"{directory.name}.incomplete{work.suffix}"))
    try:
        work.rename(directory)
    except OSError:
        if not record.exists():
            raise
        # A concurrent call finished the same calculation first.
        return _retained(directory, settings)
    return result


def _retained(directory, settings):
    """Return a stored calculation after checking its settings and artifacts."""
    retained = json.loads((directory / "properties.json").read_text())
    if retained["settings"] != settings:
        raise ValueError(f"Stored property calculation differs: {directory}")
    for name, digest in retained["files"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Stored property artifact changed: {directory / name}")
    return retained
