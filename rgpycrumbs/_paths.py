# SPDX-License-Identifier: MIT
"""Lengths, tangents and rotations of sampled paths.

The band and orbit programs share these functions. Their norms and dot
products come from :mod:`rgpycrumbs._numerics`.
"""

from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike

from rgpycrumbs._numerics import blue_norm2_rows, dot2


def path_lengths(points: ArrayLike, weight: ArrayLike = 1.0) -> np.ndarray:
    """Chord length accumulated up to each row of ``points``, from zero.

    ``weight`` scales the displacements, for example by the square roots of
    the masses. The difference comes first, so a common origin cancels.
    """
    rows = np.asarray(points, dtype=float)
    steps = blue_norm2_rows(np.diff(rows, axis=0) * weight)
    return np.r_[0.0, np.cumsum(steps)][: len(rows)]


def unit_rows(rows: ArrayLike) -> np.ndarray:
    """Scale each row to unit length and refuse a row without a direction."""
    rows = np.asarray(rows, dtype=float)
    norms = blue_norm2_rows(rows)
    if not np.all((norms > 0) & np.isfinite(norms)):
        raise ValueError("expected a finite, nonvanishing tangent at every image")
    return rows / norms[:, None]


def uphill_tangents(chords: ArrayLike, energy: ArrayLike) -> np.ndarray:
    """Unit tangent of each image from the chords to its neighbours.

    An image on a slope takes the chord to its higher neighbour. A bisector
    of both chords lets a stiff band kink there. At an extremum both chords
    enter. The larger of the two energy differences weighs the chord on the
    side of the higher neighbour, so the direction is continuous where a slope
    turns into an extremum (Henkelman and Jónsson, J. Chem. Phys. 113, 9978
    (2000), doi:10.1063/1.1323224). Equal neighbours leave the secant between
    them. The end images take their only chord.
    """
    chords = np.asarray(chords, dtype=float)
    energy = np.asarray(energy, dtype=float)
    if energy.shape != (len(chords) + 1,):
        raise ValueError("expected one energy per image and one chord between images")
    tangents = [chords[0]]
    for i, (before, after) in enumerate(pairwise(np.diff(energy))):
        if before > 0 and after > 0:
            tangent = chords[i + 1]
        elif before < 0 and after < 0:
            tangent = chords[i]
        else:
            small, large = sorted((abs(before), abs(after)))
            ratio = small / large if large else 1.0
            major, minor = (i + 1, i) if energy[i + 2] > energy[i] else (i, i + 1)
            tangent = chords[major] + ratio * chords[minor]
        tangents.append(tangent)
    return unit_rows([*tangents, chords[-1]])


def row_dots(left: ArrayLike, right: ArrayLike) -> np.ndarray:
    """Dot product of each row of ``left`` with the same row of ``right``."""
    return np.array([dot2(a, b) for a, b in zip(left, right, strict=True)])


def proper_rotation(moving: ArrayLike, reference: ArrayLike) -> np.ndarray:
    """Rotation ``R`` that brings ``moving @ R`` closest to ``reference``.

    Both arrays hold one row vector per atom, already centred and weighted.
    The singular vectors of the covariance give the best orthogonal matrix.
    If that is a mirror, reversing the weakest direction gives the best
    rotation (Umeyama, IEEE Trans. Pattern Anal. Mach. Intell. 13, 376 (1991),
    doi:10.1109/34.88573).
    """
    left, _, right = np.linalg.svd(np.transpose(moving) @ np.asarray(reference))
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    return left @ right


def phase_derivative(samples: ArrayLike) -> np.ndarray:
    """Derivative of a closed path with respect to its phase between 0 and 1.

    The rows are uniform samples of one period without the repeated end. The
    trigonometric interpolant is differentiated term by term. An even number
    of samples leaves the slope of the highest cosine open. That cosine is
    level at every sample, so it adds nothing.
    """
    samples = np.asarray(samples, dtype=float)
    beads = len(samples)
    harmonics = np.fft.rfftfreq(beads, d=1 / beads)
    if beads % 2 == 0:
        harmonics[-1] = 0
    # Subtracting a sample removes a distant origin before the transform.
    spectrum = np.fft.rfft(samples - samples[0], axis=0)
    return np.fft.irfft(2j * np.pi * harmonics[:, None] * spectrum, n=beads, axis=0)
