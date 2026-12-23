import numpy as np
import pytest

from rgpycrumbs.instanton.orbit import (
    proton_transfer_geometry,
    reconstruct_orbit,
    synthesize_orbit,
)

pytestmark = pytest.mark.pure

U = 2.0**-53


def test_reconstruction_finds_crossing_between_fluctuation_nodes():
    k, beta = 26, 4.0
    theta = np.linspace(0, np.pi, 2 * k + 1)
    x = (np.cos(24 * theta) - np.cos(8 * theta))[:, None]
    energies = x[:, 0] ** 2
    assert np.max(energies[::13]) == pytest.approx(0, abs=1e-25)
    spectrum = np.arange(k) * (2 * np.pi / beta)
    gradients = (
        -(spectrum[24] ** 2) * np.cos(24 * theta) + spectrum[8] ** 2 * np.cos(8 * theta)
    )[:, None]
    audit = reconstruct_orbit(
        x, energies, gradients, [1], beta=beta, cosines=k, reference=0
    )
    assert audit.coefficients[24, 0] == pytest.approx(1)
    assert audit.residual < 1e-10
    assert audit.action == pytest.approx(beta + beta / 4 * sum(spectrum[[8, 24]] ** 2))
    assert audit.max_potential_rise > 2


def test_rejects_off_basis_geometry():
    theta = np.linspace(0, np.pi, 9)
    with pytest.raises(ValueError, match="cosine basis"):
        reconstruct_orbit(
            np.cos(4 * theta)[:, None],
            np.zeros(9),
            np.zeros((9, 1)),
            [1],
            beta=1,
            cosines=4,
            reference=0,
        )


def synthesis_bound(coefficients, phase):
    """Rounding bound of the cosine sum for coefficients in the plain basis.

    The angle 2 pi k phase carries three rounded factors, so its absolute error
    is at most 3 * 2 pi k phase * U, and a cosine changes by no more than its
    angle. Evaluating the cosine adds U, the product and the sum over n terms
    add n * U, and the basis factor adds 2 * U.
    """
    k = np.arange(len(coefficients))[:, None]
    slope = 6 * np.pi * k * np.max(phase) + len(coefficients) + 3
    return float(np.max(np.sum(slope * np.abs(coefficients), axis=0)) * U)


def coefficient_bound(coefficients, phase):
    """Rounding bound of the coefficients recovered from a synthesized path.

    A transform of N = 2m samples has a relative error of 7 log2(N) U in the
    2-norm (Higham, Accuracy and Stability, 2nd ed., theorem 24.2). In one
    coefficient that is at most 14 log2(N) U times the largest sample. The
    rounding of the samples themselves enters twice.
    """
    largest = np.abs(coefficients).sum(axis=0).max()
    transform = 14 * np.log2(2 * (len(phase) - 1)) * U * largest
    return transform + 2 * synthesis_bound(coefficients, phase)


def test_synthesis_matches_closed_forms_at_special_times():
    rng = np.random.default_rng(3)
    c = rng.normal(size=(9, 4))
    # At tau = 0, beta/4 and beta/2 the cosines are 1, (1, 0, -1, 0) and (-1)^k.
    quarter = c[0::4].sum(axis=0) - c[2::4].sum(axis=0)
    expected = [c.sum(axis=0), quarter, c[0::2].sum(axis=0) - c[1::2].sum(axis=0)]
    phase = np.array([0, 0.25, 0.5])
    np.testing.assert_allclose(
        synthesize_orbit(c, phase), expected, rtol=0, atol=synthesis_bound(c, phase)
    )


def test_synthesis_agrees_with_chebyshev_polynomials_on_any_grid():
    # cos(k t) is the Chebyshev polynomial T_k of cos(t). Clenshaw's recurrence
    # evaluates it without a trigonometric function of k.
    rng = np.random.default_rng(4)
    c = rng.normal(size=(12, 3))
    for phase in (np.linspace(0, 0.5, 5), np.sort(rng.uniform(0, 0.5, 40))):
        expected = np.polynomial.chebyshev.chebval(np.cos(2 * np.pi * phase), c).T
        # Near an end point the recurrence loses up to k^2 units in the last place.
        slack = 12**2 * 4 * U * np.abs(c).sum(axis=0).max()
        np.testing.assert_allclose(
            synthesize_orbit(c, phase),
            expected,
            rtol=0,
            atol=slack + synthesis_bound(c, phase),
        )


def test_an_orbit_survives_a_change_of_grid():
    """The coefficients of a fine orbit grid give the nodes of a coarser one."""
    rng = np.random.default_rng(5)
    c = rng.normal(size=(8, 6)) / (1 + np.arange(8)[:, None]) ** 2
    fine = np.linspace(0, 0.5, 33)
    audit = reconstruct_orbit(
        synthesize_orbit(c, fine),
        np.zeros(33),
        np.zeros((33, 6)),
        np.ones(6),
        beta=2.0,
        cosines=8,
        reference=0,
        phase=fine,
    )
    error = coefficient_bound(c, fine)
    np.testing.assert_allclose(audit.coefficients, c, rtol=0, atol=error)
    np.testing.assert_allclose(
        synthesize_orbit(audit.coefficients, np.linspace(0, 0.5, 5)),
        synthesize_orbit(c, fine)[::8],
        rtol=0,
        atol=len(c) * error + 2 * synthesis_bound(c, fine),
    )


def test_the_two_bases_describe_the_same_path():
    rng = np.random.default_rng(6)
    plain = rng.normal(size=(5, 3))
    orthonormal = plain / np.array([1, *[np.sqrt(2)] * 4])[:, None]
    phase = np.linspace(0, 0.5, 11)
    path = synthesize_orbit(plain, phase)
    np.testing.assert_allclose(
        synthesize_orbit(orthonormal, phase, basis="orthonormal-cosine"),
        path,
        rtol=0,
        atol=2 * synthesis_bound(plain, phase),
    )
    # The functions 1 and sqrt(2) cos(2 pi k t) are orthonormal on the period,
    # so the squared coefficients add up to the mean square of the path.
    kept = {"beta": 1.0, "cosines": 5, "reference": 0}
    unit = (np.zeros(11), np.zeros((11, 3)), np.ones(3))
    audit = reconstruct_orbit(path, *unit, **kept, basis="orthonormal-cosine")
    error = coefficient_bound(plain, phase)
    np.testing.assert_allclose(audit.coefficients, orthonormal, rtol=0, atol=error)
    weights = np.array([0.5, *[1.0] * 9, 0.5]) / 10
    np.testing.assert_allclose(
        np.sum(audit.coefficients**2, axis=0),
        weights @ path**2,
        rtol=0,
        atol=4 * error * np.abs(plain).sum(axis=0).max(),
    )


@pytest.mark.parametrize(
    ("coefficients", "phase", "basis", "message"),
    [
        ([1.0, 2.0], [0.0], "cosine", "one row per cosine"),
        ([[1.0], [2.0]], 0.0, "cosine", "one row per cosine"),
        ([[1.0], [np.nan]], [0.0], "cosine", "finite"),
        ([[1.0], [2.0]], [np.inf], "cosine", "finite"),
        ([[1.0], [2.0]], [0.0], "sine", "basis"),
    ],
)
def test_synthesis_refuses_unusable_input(coefficients, phase, basis, message):
    with pytest.raises(ValueError, match=message):
        synthesize_orbit(coefficients, phase, basis=basis)


@pytest.mark.parametrize(
    "phase",
    [
        np.linspace(0, 1, 9),
        np.linspace(0, 0.5, 8),
        0.25 * (1 - np.cos(np.linspace(0, np.pi, 9))),
        np.full(9, np.nan),
    ],
)
def test_reconstruction_needs_the_even_half_period_grid(phase):
    with pytest.raises(ValueError, match="evenly spaced"):
        reconstruct_orbit(
            np.zeros((9, 1)),
            np.zeros(9),
            np.zeros((9, 1)),
            [1],
            beta=1,
            cosines=4,
            reference=0,
            phase=phase,
        )


def test_proton_geometry_follows_the_nearest_images():
    # Donor at x = 0.5 and acceptor at x = 7.5 in a cell of length 8 are
    # neighbours through the boundary, 1 apart. The proton starts 0.2 from the
    # donor, passes both at equal distance and ends 0.3 from the acceptor.
    cell = np.array([8.0, 9.0, 10.0])
    path = np.array([[0.3, 1, 1], [0.0, 1.3, 1], [-0.2, 1, 1]])
    donor, acceptor = np.array([0.5, 1, 1]), np.array([7.5, 1, 1])
    positions = np.stack([np.stack([donor, h % cell, acceptor]) for h in path])
    report = proton_transfer_geometry(positions, cell, (1, 0, 2))
    assert report["receiver_minus_donor_distance_range_angstrom"] == pytest.approx(
        [0.3 - 0.7, 0.8 - 0.2]
    )
    assert report["proton_arc_angstrom"] == pytest.approx(
        np.hypot(0.3, 0.3) + np.hypot(0.2, 0.3)
    )


@pytest.mark.parametrize(
    ("cell", "indices"),
    [
        ([8.0, 9.0, 10.0], (0, 0, 2)),
        ([8.0, 9.0], (0, 1, 2)),
        ([8.0, 0.0, 10.0], (0, 1, 2)),
        ([8.0, np.nan, 10.0], (0, 1, 2)),
    ],
)
def test_proton_geometry_refuses_unusable_input(cell, indices):
    with pytest.raises(ValueError, match="three different atoms"):
        proton_transfer_geometry(np.zeros((2, 3, 3)), cell, indices)
