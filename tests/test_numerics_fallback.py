# SPDX-License-Identifier: MIT
"""Both numeric backends against exact arithmetic, and the package without rgsafemath."""

import json
import math
import re
import subprocess
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import rgpycrumbs
from rgpycrumbs import _numerics, _numpy_kernels

pytestmark = pytest.mark.pure

PACKAGE = Path(rgpycrumbs.__file__).parent
UNIT = 2.0**-53  # Largest relative error of one rounded binary64 operation.


@pytest.fixture(params=["rgsafemath", "numpy"])
def kernels(request):
    if request.param == "numpy":
        return _numpy_kernels
    return pytest.importorskip("rgsafemath", exc_type=ImportError)


@pytest.mark.parametrize("width", [1, 2, 3, 7])
def test_row_norms_meet_the_rounding_bound(kernels, width):
    rng = np.random.default_rng(width)
    rows = rng.standard_normal((400, width)) * 10.0 ** rng.uniform(-290, 290, (400, 1))
    rows[::2] *= 10.0 ** rng.uniform(-8, 8, (200, width))
    # Each square and each of width - 1 sums rounds once. The square root
    # halves their total and rounds once more: (width + 2) / 2 units.
    bound = Decimal((width + 2) / 2 * UNIT * (1 + 1e-12))
    for row, norm in zip(rows, kernels.blue_norm2_rows(rows), strict=True):
        with localcontext() as context:
            context.prec = 60
            exact = sum(Decimal(value) ** 2 for value in row.tolist()).sqrt()
            assert abs(Decimal(float(norm)) - exact) <= bound * exact
            assert abs(Decimal(kernels.blue_norm2(row)) - exact) <= bound * exact


def test_row_norms_accept_any_memory_layout(kernels):
    block = np.random.default_rng(2).standard_normal((3, 8, 6))
    view = block[:, ::-2, ::2]
    norms = kernels.blue_norm2_rows(view)
    assert norms.shape == (3, 4)
    np.testing.assert_array_equal(norms, kernels.blue_norm2_rows(view.copy()))
    np.testing.assert_array_equal(norms, kernels.blue_norm2_rows(np.asfortranarray(view)))


def test_dot_product_keeps_its_digits_under_cancellation(kernels):
    rng = np.random.default_rng(4)
    a, b = rng.standard_normal((2, 60)) * 10.0 ** rng.uniform(-6, 6, (2, 60))
    small = rng.standard_normal((2, 5)) * 1e-5
    order = rng.permutation(125)
    x = np.concatenate((a, -a, small[0]))[order]
    y = np.concatenate((b, b, small[1]))[order]
    products = [Fraction(p) * Fraction(q) for p, q in zip(x, y, strict=True)]
    exact, size = sum(products), sum(map(abs, products))
    # Ogita, Rump and Oishi (2005), proposition 5.5.
    growth = x.size * UNIT / (1 - x.size * UNIT)
    bound = UNIT * abs(exact) + growth**2 * size
    assert abs(Fraction(kernels.dot2(x, y)) - exact) <= bound
    assert abs(Fraction(float(x @ y)) - exact) > 1000 * bound


def test_dot_product_classifies_infinities_and_cancels_overflow(kernels):
    dot = kernels.dot2
    assert dot([math.inf], [-1.0]) == -math.inf
    assert math.isnan(dot([math.inf], [0.0]))
    assert math.isnan(dot([math.inf, -math.inf], [1.0, 1.0]))
    assert dot([1e308], [2.0]) == math.inf
    assert dot([-1e308], [2.0]) == -math.inf
    assert dot([1e308, 3.0, 1e308], [2.0, 4.0, -2.0]) == 12.0


def test_sum_is_correctly_rounded_in_any_order(kernels):
    rng = np.random.default_rng(8)
    terms = rng.standard_normal(200) * 10.0 ** rng.uniform(-30, 30, 200)
    terms = np.concatenate((terms, -terms[:150], [1e308, 1e308, -1e308, -1e308]))
    expected = float(sum(map(Fraction, terms.tolist())))
    for _ in range(8):
        assert kernels.repro_sum(rng.permutation(terms)) == expected


@pytest.mark.parametrize(
    "a",
    [1e-300, 1e-17, 1e-5, 0.3, math.log(2), math.nextafter(math.log(2), 1), 1, 40, 700],
)
def test_log1mexp_meets_the_rounding_bound(kernels, a):
    # exp and expm1 are within one ulp, or two units. The logarithm magnifies
    # that by at most 1 / log(2), where the forms change, and adds one ulp.
    with localcontext() as context:
        context.prec = 700
        exact = (1 - (-Decimal(a)).exp()).ln()
        assert abs(Decimal(kernels.log1mexp(a)) - exact) <= 5 * Decimal(UNIT) * -exact


def test_angles_meet_the_rounding_bound(kernels):
    rng = np.random.default_rng(16)
    # A unit vector carries (3 + 2) / 2 + 1 units from its norm and division.
    # Both vectors shift |u - v| and |u + v| by twice that, which turns the
    # angle by at most 2 sqrt(2) times it. The two outer norms and their
    # subtractions add 7 units of sin(angle), and atan2 2 units of the angle.
    for _ in range(400):
        u, v = rng.integers(-1000, 1001, (2, 3))
        normal = np.cross(u, v)
        # The products of these integers are exact.
        exact = math.atan2(math.sqrt(int(normal @ normal)), int(u @ v))
        units = 2 * math.sqrt(2) * 3.5 + 7 * math.sin(exact) + (2 + 3) * exact
        angle = kernels.angle_rad(np.ldexp(1.0 * u, 900), np.ldexp(1.0 * v, -900))
        assert abs(angle - exact) <= units * UNIT


@pytest.mark.parametrize("tangent", [1e-3, 1e-8, 1e-13, 1e-200])
def test_small_angles_keep_their_relative_accuracy(kernels, tangent):
    x, y = [1.0, 0.0, 0.0], [1.0, tangent, 0.0]
    small, large = kernels.angle_rad(x, y), kernels.angle_rad(x, np.negative(y))
    assert small == pytest.approx(math.atan(tangent), rel=8 * UNIT, abs=0)
    assert large == pytest.approx(math.pi - math.atan(tangent), rel=8 * UNIT, abs=0)


@pytest.fixture(params=["gauss_jacobi_quad", "numpy"])
def gauss_jacobi(request):
    if request.param == "numpy":
        return _numpy_kernels.gauss_jacobi
    return pytest.importorskip("gauss_jacobi_quad", exc_type=ImportError).gauss_jacobi


@pytest.mark.parametrize("npts", [1, 2, 7, 32])
@pytest.mark.parametrize(
    ("alpha", "beta"), [(0.0, 0.5), (0.0, 0.0), (-0.5, -0.5), (2.0, -0.3), (-0.6, 0.6)]
)
def test_quadrature_reproduces_the_moments(gauss_jacobi, npts, alpha, beta):
    nodes, weights = gauss_jacobi(npts, alpha, beta)
    assert np.all(np.diff(nodes, prepend=-1.0, append=1.0) > 0)
    total = 2 ** (alpha + beta + 1) * math.gamma(alpha + 1) * math.gamma(beta + 1)
    total /= math.gamma(alpha + beta + 2)
    moment = total
    # The compiled rule takes a constant of its weights from four log-gammas,
    # unless an exponent is zero. Two units of each add up to a relative error.
    constant = 0.0
    if alpha and beta and gauss_jacobi is not _numpy_kernels.gauss_jacobi:
        shifts = (alpha, beta, alpha + beta, 0.0)
        constant = sum(2 * abs(math.lgamma(npts + 1 + shift)) for shift in shifts)
    # The rule integrates (1 + x)**k exactly up to k = 2 npts - 1. The nodes are
    # the eigenvalues of a matrix within npts + 8 units of the Jacobi matrix J,
    # and |1 + J| <= 2, so moment k moves by k 2**(k - 1) times that. Rounding of
    # the powers and of the recursion adds 6 k units, the gamma functions 20.
    for k in range(2 * npts):
        units = k * 2.0 ** (k - 1) * (npts + 8) * total / moment + 6 * k + 20 + constant
        result = _numpy_kernels.dot2(weights, (1 + nodes) ** k)
        assert result == pytest.approx(moment, rel=units * UNIT, abs=0)
        moment *= 2 * (beta + k + 1) / (alpha + beta + k + 2)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((0, 0.0, 0.5), "npts must be positive"),
        ((4, -1.0, 0.5), "alpha must be greater than -1"),
        ((4, 0.0, math.nan), "beta must be greater than -1"),
    ],
)
def test_impossible_quadrature_rules_are_rejected(gauss_jacobi, arguments, message):
    with pytest.raises(RuntimeError, match=message):
        gauss_jacobi(*arguments)


def test_quadrature_needs_no_compiled_library(monkeypatch):
    monkeypatch.setitem(sys.modules, "gauss_jacobi_quad", None)
    for result, expected in zip(
        _numerics.gauss_jacobi(5, 0.0, 0.5),
        _numpy_kernels.gauss_jacobi(5, 0.0, 0.5),
        strict=True,
    ):
        np.testing.assert_array_equal(result, expected)


SPECIAL_VALUES = [
    ("blue_norm2", [[]]),
    ("blue_norm2", [[[0.0, 0.0], [-0.0, 0.0]]]),
    ("blue_norm2", [[math.inf, math.nan]]),
    ("blue_norm2", [[1.0, -math.inf]]),
    ("blue_norm2", [[3 * 5e-324, 4 * 5e-324]]),
    ("blue_norm2", [[1.7e308, 1.7e308]]),
    ("blue_norm2_rows", [np.zeros((0, 3))]),
    ("blue_norm2_rows", [np.zeros((2, 0))]),
    ("blue_norm2_rows", [[3.0, 4.0]]),
    ("blue_norm2_rows", [[[math.nan, math.inf], [1, -math.inf], [0, 0], [3, 4]]]),
    ("dot2", [[], []]),
    ("dot2", [[[1.0, 2.0], [3.0, 4.0]], [1.0, 1.0, 1.0, 1.0]]),
    ("dot2", [[math.inf, 1.0], [0.0, 1.0]]),
    ("dot2", [[math.inf, 1.0], [-1.0, 1.0]]),
    ("dot2", [[1e160, 1.0], [1e150, 1.0]]),
    ("repro_sum", [[]]),
    ("repro_sum", [[math.inf, -1e308, -1e308]]),
    ("repro_sum", [[math.inf, -math.inf]]),
    ("repro_sum", [[math.nan, math.inf]]),
    ("repro_sum", [[1e308, 1e308]]),
    ("repro_sum", [[-1e308, -1e308]]),
    ("log1mexp", [math.nan]),
    ("log1mexp", [-1.0]),
    ("log1mexp", [0.0]),
    ("log1mexp", [math.inf]),
    ("angle_rad", [[], []]),
    ("angle_rad", [[0.0, 0.0], [1.0, 0.0]]),
    ("angle_rad", [[1.0, 0.0], [math.inf, 0.0]]),
    ("angle_rad", [[1.0, math.nan], [1.0, 0.0]]),
    ("angle_rad", [[1.0, 0.0], [-2.0, 0.0]]),
    ("exp_certified", [0.0]),
    ("exp_certified", [-math.inf]),
    ("exp_certified", [math.inf]),
    ("exp_certified", [math.nan]),
    ("exp_certified", [1000.0]),
    ("ln_certified", [1.0]),
    ("ln_certified", [0.0]),
    ("ln_certified", [-1.0]),
    ("ln_certified", [math.inf]),
    ("ln_certified", [math.nan]),
    ("log10_certified", [10.0]),
    ("log10_certified", [0.0]),
    ("log10_certified", [-1.0]),
    ("log10_certified", [math.inf]),
    ("log10_certified", [math.nan]),
    ("asin_certified", [0.0]),
    ("asin_certified", [2.0]),
    ("asin_certified", [math.nan]),
    ("sin_certified", [0.0]),
    ("sin_certified", [math.inf]),
    ("sin_certified", [math.nan]),
    ("cos_certified", [0.0]),
    ("cos_certified", [math.inf]),
    ("cos_certified", [math.nan]),
    ("hypot_certified", [3.0, 4.0]),
    ("hypot_certified", [math.inf, math.nan]),
    ("hypot_certified", [3.0 * 2.0**1000, 4.0 * 2.0**1000]),
]


@pytest.mark.parametrize(("name", "arguments"), SPECIAL_VALUES)
def test_special_values_and_shapes_agree(name, arguments):
    compiled = pytest.importorskip("rgsafemath", exc_type=ImportError)
    expected = getattr(compiled, name)(*arguments)
    result = getattr(_numpy_kernels, name)(*arguments)
    assert np.shape(result) == np.shape(expected)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        ("blue_norm2_rows", [1.0], "component axis"),
        ("dot2", [[1.0], [1.0, 2.0]], "same number of elements"),
        ("angle_rad", [[1.0], [1.0, 2.0]], "same number of elements"),
    ],
)
def test_unusable_shapes_are_rejected(kernels, name, arguments, message):
    with pytest.raises(ValueError, match=message):
        getattr(kernels, name)(*arguments)


def _importers(module):
    """Package files with an import of the module, as posix paths."""
    statement = re.compile(rf"^\s*(?:from|import) {re.escape(module)}\b", re.MULTILINE)
    return [
        path.relative_to(PACKAGE.parent).with_suffix("").as_posix()
        for path in sorted(PACKAGE.rglob("*.py"))
        if statement.search(path.read_text(encoding="utf-8"))
    ]


def test_one_module_imports_the_compiled_library():
    assert _importers("rgsafemath") == ["rgpycrumbs/_numerics"]


WITHOUT_LIBRARY = """
import importlib, json, sys

sys.modules["rgsafemath"] = None  # Every import of it now raises ImportError.
loaded = []
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except ImportError as error:
        # The module needs another package. It is missing here, or it asks for
        # the compiled library itself.
        trace = error.__traceback__
        while trace.tb_next:
            trace = trace.tb_next
        importer = trace.tb_frame.f_globals["__name__"].partition(".")[0]
        assert "rgsafemath" not in str(error) or importer != "rgpycrumbs", name
    else:
        loaded.append(name)
from rgpycrumbs import _numerics, kinetics

print(json.dumps([
    _numerics.BACKEND, kinetics.log_finite_bead_partition([3.0, 0.5], 1), loaded
]))
"""


def test_package_computes_without_the_compiled_library():
    modules = [path.replace("/", ".") for path in _importers("rgpycrumbs._numerics")]
    completed = subprocess.run(
        [sys.executable, "-c", WITHOUT_LIBRARY, *modules],
        capture_output=True,
        text=True,
        check=True,
    )
    backend, log_partition, loaded = json.loads(completed.stdout.splitlines()[-1])
    assert backend == "numpy"
    # One bead has the classical partition 1 / x for each mode.
    assert log_partition == pytest.approx(-math.log(1.5), rel=8 * UNIT, abs=0)
    assert {"rgpycrumbs.kinetics", "rgpycrumbs.instanton.orbit"} <= set(loaded)
