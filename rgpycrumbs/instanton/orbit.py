"""Synthesis and diagnostics of a reflected cosine half orbit in atomic units.

A coordinate of a periodic orbit with two turning points is a cosine series
``x(tau) = sum_k c_k cos(2 pi k tau / beta)`` in the imaginary time. Solvers
normalize the series in two ways: ``cosine`` is the sum as written, and
``orthonormal-cosine`` multiplies every function with k > 0 by the square root
of two. The functions here take the name of the convention in ``basis``.
"""

from dataclasses import dataclass

import numpy as np

from rgpycrumbs._numerics import blue_norm2_rows, dot2, repro_sum


@dataclass(frozen=True)
class OrbitAudit:
    """Reconstructed coefficients and diagnostics in atomic units."""

    coefficients: np.ndarray
    action: float
    kinetic_action: float
    residual: float
    max_potential_rise: float
    reconstruction_error: float


def _basis_scale(basis, cosines):
    """Amplitude of each basis function, one row per cosine."""
    amplitudes = {"cosine": 1.0, "orthonormal-cosine": np.sqrt(2)}
    if basis not in amplitudes:
        msg = f"the basis must be one of {', '.join(amplitudes)}, not {basis!r}"
        raise ValueError(msg)
    scale = np.full((cosines, 1), amplitudes[basis])
    scale[:1] = 1
    return scale


def synthesize_orbit(coefficients, phase, *, basis="cosine"):
    """Evaluate a cosine orbit at imaginary times given as fractions tau/beta.

    ``coefficients`` holds one row per cosine and one column per coordinate.
    The result has one row per time. The times do not have to belong to the grid
    that determined the coefficients: ``np.linspace(0, 0.5, n)`` places a half
    orbit on the n nodes of a fluctuation grid.
    """
    coefficients = np.asarray(coefficients, dtype=float)
    phase = np.asarray(phase, dtype=float)
    if coefficients.ndim != 2 or phase.ndim != 1:
        msg = "coefficients need one row per cosine, and the times one dimension"
        raise ValueError(msg)
    if not (np.isfinite(coefficients).all() and np.isfinite(phase).all()):
        msg = "coefficients and times must be finite"
        raise ValueError(msg)
    modes = np.arange(len(coefficients))
    return np.cos(2 * np.pi * np.outer(phase, modes)) @ (
        _basis_scale(basis, len(coefficients)) * coefficients
    )


def _reflect_transform(samples):
    return np.fft.rfft(np.concatenate((samples, samples[-2:0:-1]), axis=0), axis=0).real


def reconstruct_orbit(
    positions,
    energy,
    gradients,
    masses,
    *,
    beta,
    cosines,
    reference,
    phase=None,
    basis="cosine",
    geometry_atol=1e-8,
):
    """Reconstruct the mode-major coefficients of an ordered cosine half orbit.

    Sample row i is at imaginary time beta*i/(2*m), where m is the
    number of rows minus one. The orbit quadrature requires m >= 2*cosines.
    Pass the declared times tau/beta as ``phase`` to have them checked against
    this grid. Positions are in Bohr, energies in Hartree, gradients in
    Hartree/Bohr, and masses in electron masses, one mass per Cartesian
    coordinate. The coefficients follow the convention named by ``basis``.
    The residual is the largest absolute mass-weighted Galerkin component
    for the ``cosine`` convention, whichever ``basis`` names.
    The energy reference sets the zero of the potential in the action.

    The potential and its projections are integrated with the trapezoid rule.
    Its 2*m intervals per period integrate every trigonometric polynomial of
    degree below 2*m exactly, and for an analytic periodic integrand the error
    falls geometrically with m (Trefethen and Weideman 2014,
    doi:10.1137/130932132).
    """
    positions, energy, gradients, masses = (
        np.asarray(value, dtype=float) for value in (positions, energy, gradients, masses)
    )
    if positions.ndim != 2 or positions.shape[1] == 0:
        msg = "positions must be a nonempty node-by-coordinate array"
        raise ValueError(msg)
    nodes, dof = positions.shape
    m = nodes - 1
    if not isinstance(cosines, (int, np.integer)) or not 2 <= cosines <= m // 2:
        msg = "the orbit grid requires at least 2 * cosines + 1 nodes"
        raise ValueError(msg)
    if (
        gradients.shape != positions.shape
        or energy.shape != (nodes,)
        or masses.shape != (dof,)
    ):
        msg = "energy, gradient and mass shapes must match the orbit"
        raise ValueError(msg)
    if (
        not all(
            np.isfinite(value).all() for value in (positions, energy, gradients, masses)
        )
        or (masses <= 0).any()
        or not np.isfinite([reference, beta, geometry_atol]).all()
        or beta <= 0
        or geometry_atol < 0
    ):
        msg = "require finite input, positive masses and beta, and nonnegative tolerance"
        raise ValueError(msg)
    times = np.arange(nodes) / (2 * m)
    if phase is not None and not (
        np.shape(phase) == times.shape and np.allclose(phase, times, rtol=0, atol=1e-12)
    ):
        msg = "the orbit nodes must be evenly spaced between 0 and half a period"
        raise ValueError(msg)

    coefficients = _reflect_transform(positions)[:cosines] / m
    coefficients[0] *= 0.5
    modes = np.arange(cosines)
    error = float(np.max(np.abs(synthesize_orbit(coefficients, times) - positions)))
    if error > geometry_atol:
        msg = f"samples differ from the declared cosine basis by {error:.3g} Bohr"
        raise ValueError(msg)

    kinetic_weight = ((2 * np.pi / beta * modes) ** 2 * beta / 2)[:, None] * masses
    kinetic = float(dot2(kinetic_weight * coefficients, coefficients) / 2)
    projected = _reflect_transform(gradients)[:cosines] * (beta / (2 * m))
    residual = (projected + kinetic_weight * coefficients) / np.sqrt(masses)
    shifted = energy - reference
    potential = (repro_sum(shifted[1:-1]) + (shifted[0] + shifted[-1]) / 2) * beta / m
    return OrbitAudit(
        coefficients / _basis_scale(basis, cosines),
        kinetic + float(potential),
        kinetic,
        float(np.max(np.abs(residual))),
        float(np.max(shifted)),
        error,
    )


def proton_transfer_geometry(positions, cell, indices):
    """Measure a proton half-orbit in an orthorhombic cell, in angstroms."""
    positions, cell = np.asarray(positions), np.asarray(cell)
    h, donor, acceptor = indices
    if len(set(indices)) != 3 or cell.shape != (3,) or not np.all(cell > 0):
        msg = "require three different atoms and positive orthorhombic cell lengths"
        raise ValueError(msg)

    def mic(value):
        return value - cell * np.rint(value / cell)

    hydrogen = positions[:, h]
    nh = blue_norm2_rows(mic(positions[:, acceptor] - hydrogen))
    oh = blue_norm2_rows(mic(positions[:, donor] - hydrogen))
    x = nh - oh
    return {
        "receiver_minus_donor_distance_range_angstrom": [float(x.min()), float(x.max())],
        "proton_arc_angstrom": float(
            repro_sum(blue_norm2_rows(mic(np.diff(hydrogen, axis=0))))
        ),
    }
