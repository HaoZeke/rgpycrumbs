"""Coordinate and energy contracts for the IDW landscape."""

import numpy as np
import pytest

from rgpycrumbs.surfaces import InverseDistanceSurface, get_surface_model


def test_shepard_at_and_between_observations():
    factory = get_surface_model("idw")
    assert factory is InverseDistanceSurface
    points = [[0, 0], [3, 0]]
    surface = factory(points, [-1, 4], smoothing=0.1, optimize=True)
    np.testing.assert_array_equal(surface(points), [-1, 4])
    np.testing.assert_allclose(
        surface([[1, 0], [1.5, 0], [2, 0]]), [0, 1.5, 3], atol=1e-15
    )
    assert not hasattr(surface, "predict_var")


def test_coincident_sites_share_the_weight_at_an_observation():
    surface = InverseDistanceSurface([[1], [1], [2]], [-4, 6, 10])
    np.testing.assert_array_equal(surface([[1], [2]]), [1, 10])
    np.testing.assert_allclose(surface([[1.5]]), [4])


def test_off_path_predictions_stay_in_the_observed_range_across_batches():
    x = np.arange(1001)[:, None] * [1e-6, 0.0]
    energy = np.linspace(0.0, 0.107, len(x))
    surface = InverseDistanceSurface(x, energy)
    np.testing.assert_array_equal(surface(x), energy)
    np.testing.assert_allclose(surface(x[[500]] + [0, 1]), [0.0535])
    values = surface(x + [0, 0.05])
    assert np.all((energy.min() <= values) & (values <= energy.max()))


@pytest.mark.parametrize(
    ("x", "y"), [([], []), ([[0.0]], [np.nan]), ([[np.inf]], [1]), ([[0.0]], [1, 2])]
)
def test_invalid_observations(x, y):
    with pytest.raises(ValueError):
        InverseDistanceSurface(x, y)


def test_invalid_query():
    surface = InverseDistanceSurface([[0, 0]], [0])
    with pytest.raises(ValueError, match="dimension"):
        surface([[1]])
    with pytest.raises(ValueError, match="finite"):
        surface([[np.nan, 0]])
