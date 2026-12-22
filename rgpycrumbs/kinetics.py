"""Harmonic rate analysis from stationary-point vibrational spectra."""

import operator
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from rgpycrumbs._numerics import log1mexp, repro_sum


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
    from scipy.constants import Boltzmann, c, electron_volt, h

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

    kt = Boltzmann * temperature
    beta_barrier = barrier_ev * electron_volt / kt
    reactant_hz = 100 * c * reactant
    saddle_hz = 100 * c * saddle[saddle > 0]

    # A shared mode can be many orders of magnitude larger than the
    # activation free energy. Accumulate both spectra before rounding.
    classical = repro_sum(np.r_[np.log(reactant_hz), -np.log(saddle_hz)]) - beta_barrier
    frequencies = np.concatenate((reactant_hz, saddle_hz))
    signs = np.ones_like(frequencies)
    signs[reactant_hz.size :] = -1.0

    def quantum_rate(thermal, barrier):
        x = h * frequencies / thermal
        tail = np.fromiter(map(log1mexp, x), dtype=float, count=x.size)
        return repro_sum(
            np.r_[np.log(thermal / h), -barrier, signs * (0.5 * x), signs * tail]
        )

    quantum = np.fromiter(
        (quantum_rate(t, b) for t, b in zip(kt.flat, beta_barrier.flat, strict=True)),
        dtype=float,
        count=temperature.size,
    ).reshape(temperature.shape)
    return HarmonicLogRates(classical, quantum)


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
    tail = np.fromiter(map(log1mexp, 2 * arg.ravel()), dtype=float, count=arg.size)
    result = -repro_sum(np.concatenate((arg.ravel(), tail)))
    if not np.isfinite(result):
        raise ValueError("non-finite bead partition")
    return result
