"""Harmonic rate analysis from stationary-point vibrational spectra."""

import math
import operator
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from rgpycrumbs._constants import BOLTZMANN, ELECTRON_VOLT, LIGHT_SPEED_CM, PLANCK
from rgpycrumbs._numerics import (
    ln_certified,
    ln_certified_slice,
    log1mexp_slice,
    repro_sum,
)


class HarmonicLogRates(NamedTuple):
    """Natural logarithms of rates in inverse seconds, with the temperature shape."""

    classical: ArrayLike
    quasi_quantum: ArrayLike


def harmonic_log_rates(
    reactant_cm: ArrayLike,
    saddle_cm: ArrayLike,
    barrier_ev: float,
    temperature_k: ArrayLike,
) -> HarmonicLogRates:
    """Compute vibrational HTST and qq-HTST rates for one reaction path.

    Spectra contain signed internal wavenumbers (cm⁻¹). Supply the electronic
    barrier in eV and a scalar or array of temperatures in kelvin. Project
    out rigid modes first. Symmetry and rotational factors are external.
    """
    temperature = np.asarray(temperature_k, dtype=float)
    reactant = np.asarray(reactant_cm, dtype=float)
    saddle = np.asarray(saddle_cm, dtype=float)
    if not np.all(np.isfinite(temperature) & (temperature > 0)) or not np.isfinite(
        barrier_ev
    ):
        raise ValueError(
            "expected positive finite temperature and finite electronic barrier"
        )
    if reactant.ndim != 1 or reactant.size == 0 or reactant.shape != saddle.shape:
        raise ValueError("expected matching nonempty one-dimensional internal spectra")
    if not np.all(np.isfinite(reactant) & (reactant > 0)):
        raise ValueError("reactant wavenumbers must be positive and finite")
    if (
        not np.all(np.isfinite(saddle) & (saddle != 0))
        or np.count_nonzero(saddle < 0) != 1
    ):
        raise ValueError(
            "expected a finite saddle spectrum with exactly one unstable mode"
        )

    kt = BOLTZMANN * temperature
    beta_barrier = barrier_ev * ELECTRON_VOLT / kt
    reactant_hz = LIGHT_SPEED_CM * reactant
    saddle_hz = LIGHT_SPEED_CM * saddle[saddle > 0]

    # A shared mode can be many orders of magnitude larger than the
    # activation free energy. Accumulate both spectra before rounding.
    classical = (
        repro_sum(np.r_[ln_certified_slice(reactant_hz), -ln_certified_slice(saddle_hz)])
        - beta_barrier
    )
    frequencies = np.concatenate((reactant_hz, saddle_hz))
    signs = np.ones_like(frequencies)
    signs[reactant_hz.size :] = -1.0

    def quantum_rate(thermal, barrier):
        x = PLANCK * frequencies / thermal
        tail = log1mexp_slice(x)
        return repro_sum(
            np.r_[
                ln_certified(thermal / PLANCK),
                -barrier,
                signs * (0.5 * x),
                signs * tail,
            ]
        )

    quantum = np.fromiter(
        (quantum_rate(t, b) for t, b in zip(kt.flat, beta_barrier.flat, strict=True)),
        dtype=float,
        count=temperature.size,
    ).reshape(temperature.shape)
    return HarmonicLogRates(classical, quantum)


def crossover_temperature(wavenumber_cm: float) -> float:
    """Temperature in kelvin below which a barrier supports an instanton.

    This is ``hbar |omega| / (2 pi k_B)`` for the unstable mode in cm⁻¹
    (Affleck, Phys. Rev. Lett. 46, 388 (1981), doi:10.1103/PhysRevLett.46.388).
    """
    if not math.isfinite(wavenumber_cm) or wavenumber_cm == 0:
        raise ValueError("expected a finite nonzero wavenumber")
    return PLANCK * LIGHT_SPEED_CM * abs(wavenumber_cm) / (2 * math.pi * BOLTZMANN)


def require_finite_columns(table, columns, *, label="table") -> None:
    """Raise if a named column is missing, empty, or not finite."""
    names = table.dtype.names or ()
    missing = [name for name in columns if name not in names]
    if missing:
        raise ValueError(f"{label} is missing {', '.join(missing)}")
    for name in columns:
        values = np.atleast_1d(np.asarray(table[name], dtype=float))
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError(f"{label} column {name} must be finite")


def _bead_count(beads) -> int:
    if isinstance(beads, bool | np.bool_):
        raise ValueError("bead count must be a positive integer")
    try:
        count = operator.index(beads)
    except TypeError as exc:
        raise ValueError("bead count must be a positive integer") from exc
    if count < 1:
        raise ValueError("bead count must be a positive integer")
    return count


def log_finite_bead_partition(beta_hbar_omega, beads):
    """Log partition of positive harmonic modes on a primitive P-bead ring."""
    quanta = np.asarray(beta_hbar_omega, dtype=float)
    if quanta.ndim == 0:
        quanta = quanta.reshape(1)
    if quanta.size == 0 or not np.isfinite(quanta).all() or np.any(quanta <= 0):
        raise ValueError("expected positive finite beta*hbar*omega")
    count = _bead_count(beads)
    arg = count * np.arcsinh(quanta / (2 * count))
    tail = log1mexp_slice(2 * arg.ravel())
    result = -repro_sum(np.concatenate((arg.ravel(), tail)))
    if not np.isfinite(result):
        raise ValueError("non-finite bead partition")
    return result


def log_inertia_det(positions: ArrayLike, masses: ArrayLike) -> float:
    """Log determinant of the inertia tensor of a molecule or a full ring.

    Each of the P beads of a ring has the weight 1/P. Half the difference of
    two determinants is the log ratio of two classical rotational partition
    functions.
    """
    masses = np.asarray(masses, dtype=float)
    positions = np.asarray(positions, dtype=float).reshape(-1, len(masses), 3)
    centered = positions - np.average(positions.mean(axis=0), axis=0, weights=masses)
    second = np.einsum("pni,n,pnj->ij", centered, masses, centered) / len(positions)
    moments = np.zeros(3)
    if np.isfinite(second).all():
        moments = np.linalg.eigvalsh(np.trace(second) * np.eye(3) - second)
    # Rounding leaves a linear molecule a moment far below this bound.
    if moments[0] <= 1e-12 * moments[-1]:
        raise ValueError("expected a nonlinear molecule with positive moments of inertia")
    return repro_sum(ln_certified_slice(moments))
