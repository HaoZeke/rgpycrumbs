# SPDX-License-Identifier: MIT
"""Batched kinetic reductions and campaign load balancing via ``rgweave``.

When ``rgweave`` is importable, multi-state kinetic Monte Carlo (AKMC) escape
rates, heterogeneous vibrational HTST reaction spectra, and campaign cost
sharding execute in a single zero-copy batched call with adaptive precision
escalation and per-item provenance receipts. When ``rgweave`` is not installed,
the module falls back cleanly to NumPy / ``rgsafemath`` so callers never break.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rgpycrumbs._constants import BOLTZMANN, ELECTRON_VOLT, LIGHT_SPEED_CM
from rgpycrumbs._numerics import ln_certified_slice, repro_sum

try:
    import rgweave as _rgweave

    WEAVE_BACKEND = "rgweave"
except ImportError:
    _rgweave = None
    WEAVE_BACKEND = "numpy"

__all__ = [
    "WEAVE_BACKEND",
    "balance_kinetic_campaigns",
    "batched_harmonic_classical_log_rates",
    "batched_log_escape_rates",
]


def _pack_ragged_rows(
    rows: Sequence[ArrayLike],
) -> tuple[NDArray[np.float64], NDArray[np.uint64]]:
    arrays = [np.ascontiguousarray(r, dtype=np.float64).ravel() for r in rows]
    lengths = [arr.size for arr in arrays]
    if any(n == 0 for n in lengths):
        raise ValueError("each batch item must contain at least one element")
    offsets = np.empty(len(arrays) + 1, dtype=np.uint64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    values = np.concatenate(arrays) if arrays else np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("expected finite float64 inputs")
    return values, offsets


def _numpy_logsumexp_1d(x: NDArray[np.float64]) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def batched_log_escape_rates(
    log_rates: ArrayLike | Sequence[ArrayLike],
    *,
    rtol: float = 1e-12,
    return_receipt: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], dict[str, Any] | None]:
    """Compute total escape log-rates ``ln(sum_j exp(log_k_{b,j}))`` across states.

    Accepts either a 2D array ``[B, M]`` (fixed process table per state) or a
    sequence of 1D arrays (ragged KMC process tables with different process
    counts per basin). When ``rgweave`` is installed, all states run in one
    batched ``Op::LogSumExp`` call with per-state adaptive precision escalation.
    """
    is_dense = isinstance(log_rates, np.ndarray) and log_rates.ndim == 2
    if is_dense:
        arr = np.ascontiguousarray(log_rates, dtype=np.float64)
        if arr.shape[0] == 0:
            empty = np.empty(0, dtype=np.float64)
            return (empty, None) if return_receipt else empty
        if arr.shape[1] == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("expected nonempty finite 2D log_rates array")
        if _rgweave is not None:
            budget = _rgweave.Budget(rtol=rtol)
            with _rgweave.run("logsumexp", arr, budget=budget) as res:
                vals = np.array(res.values, dtype=np.float64, copy=True)
                receipt = res.receipt if return_receipt else None
            return (vals, receipt) if return_receipt else vals
        m = np.max(arr, axis=1)
        vals = m + np.log(np.sum(np.exp(arr - m[:, None]), axis=1))
        return (vals, None) if return_receipt else vals

    rows = list(log_rates)
    if not rows:
        empty = np.empty(0, dtype=np.float64)
        return (empty, None) if return_receipt else empty
    values, offsets = _pack_ragged_rows(rows)
    if _rgweave is not None:
        ragged = _rgweave.Ragged(values, offsets)
        budget = _rgweave.Budget(rtol=rtol)
        with _rgweave.run("logsumexp", ragged, budget=budget) as res:
            vals = np.array(res.values, dtype=np.float64, copy=True)
            receipt = res.receipt if return_receipt else None
        return (vals, receipt) if return_receipt else vals

    vals = np.empty(len(rows), dtype=np.float64)
    for idx in range(len(rows)):
        vals[idx] = _numpy_logsumexp_1d(values[int(offsets[idx]) : int(offsets[idx + 1])])
    return (vals, None) if return_receipt else vals


def batched_harmonic_classical_log_rates(
    reactant_spectra_cm: Sequence[ArrayLike],
    saddle_spectra_cm: Sequence[ArrayLike],
    barriers_ev: ArrayLike,
    temperature_k: float,
    *,
    rtol: float = 1e-12,
    return_receipt: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], dict[str, Any] | None]:
    """Compute classical vibrational HTST log-rates for a ragged batch of paths.

    Each path ``b`` may belong to a different adsorbate or slab size (different
    vibrational mode count). All spectral log-sums and barrier offsets are
    packed into one contiguous ``rgweave.Ragged`` batch and reduced with
    adaptive precision escalation (``Op::Sum``).
    """
    if not np.isfinite(temperature_k) or temperature_k <= 0.0:
        raise ValueError("temperature_k must be positive and finite")
    barriers = np.asarray(barriers_ev, dtype=np.float64).ravel()
    n_paths = len(reactant_spectra_cm)
    if len(saddle_spectra_cm) != n_paths or barriers.size != n_paths:
        raise ValueError("reactant_spectra, saddle_spectra, and barriers must match")
    if not np.all(np.isfinite(barriers)):
        raise ValueError("barriers_ev must be finite")
    if n_paths == 0:
        empty = np.empty(0, dtype=np.float64)
        return (empty, None) if return_receipt else empty

    kt = BOLTZMANN * float(temperature_k)
    terms: list[NDArray[np.float64]] = []
    for r_cm, s_cm, barrier in zip(
        reactant_spectra_cm, saddle_spectra_cm, barriers, strict=True
    ):
        reactant = np.asarray(r_cm, dtype=np.float64)
        saddle = np.asarray(s_cm, dtype=np.float64)
        if reactant.ndim != 1 or reactant.size == 0 or reactant.shape != saddle.shape:
            raise ValueError("expected matching nonempty 1D internal spectra")
        if not np.all(np.isfinite(reactant) & (reactant > 0.0)):
            raise ValueError("reactant wavenumbers must be positive and finite")
        if (
            not np.all(np.isfinite(saddle) & (saddle != 0.0))
            or int(np.count_nonzero(saddle < 0.0)) != 1
        ):
            raise ValueError(
                "expected a finite saddle spectrum with exactly one unstable mode"
            )
        reactant_hz = LIGHT_SPEED_CM * reactant
        saddle_hz = LIGHT_SPEED_CM * saddle[saddle > 0.0]
        beta_barrier = float(barrier) * ELECTRON_VOLT / kt
        row = np.concatenate(
            (
                ln_certified_slice(reactant_hz),
                -ln_certified_slice(saddle_hz),
                np.array([-beta_barrier], dtype=np.float64),
            )
        )
        terms.append(row)

    values, offsets = _pack_ragged_rows(terms)
    if _rgweave is not None:
        ragged = _rgweave.Ragged(values, offsets)
        budget = _rgweave.Budget(rtol=rtol)
        with _rgweave.run("sum", ragged, budget=budget) as res:
            vals = np.array(res.values, dtype=np.float64, copy=True)
            receipt = res.receipt if return_receipt else None
        return (vals, receipt) if return_receipt else vals

    vals = np.array([repro_sum(row) for row in terms], dtype=np.float64)
    return (vals, None) if return_receipt else vals


def balance_kinetic_campaigns(
    costs: ArrayLike,
    workers: int | Sequence[float],
) -> NDArray[np.int64]:
    """Assign variable-cost kinetic or saddle-search jobs to workers via LPT."""
    cost_arr = np.ascontiguousarray(costs, dtype=np.float64).ravel()
    if cost_arr.size == 0:
        return np.empty(0, dtype=np.int64)
    if not np.all(np.isfinite(cost_arr) & (cost_arr >= 0.0)):
        raise ValueError("costs must be finite and non-negative")
    if _rgweave is not None:
        return np.asarray(_rgweave.balance(cost_arr, workers), dtype=np.int64)

    speeds = (
        np.ones(int(workers), dtype=np.float64)
        if isinstance(workers, int | np.integer)
        else np.asarray(workers, dtype=np.float64).ravel()
    )
    if speeds.size == 0 or not np.all(np.isfinite(speeds) & (speeds > 0.0)):
        raise ValueError("workers must define positive finite speeds")
    loads = np.zeros(speeds.size, dtype=np.float64)
    owners = np.empty(cost_arr.size, dtype=np.int64)
    for idx in np.argsort(-cost_arr, kind="stable"):
        finish = (loads + cost_arr[idx]) / speeds
        w = int(np.argmin(finish))
        loads[w] += cost_arr[idx]
        owners[idx] = w
    return owners
