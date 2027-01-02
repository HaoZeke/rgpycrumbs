# SPDX-License-Identifier: MIT
"""Tests for batched kinetic reductions and sharding in ``rgpycrumbs.weave``."""

import numpy as np
import pytest

from rgpycrumbs.kinetics import harmonic_log_rates
from rgpycrumbs.weave import (
    WEAVE_BACKEND,
    balance_kinetic_campaigns,
    batched_harmonic_classical_log_rates,
    batched_log_escape_rates,
)


def _ref_logsumexp(row: np.ndarray) -> float:
    m = float(np.max(row))
    return m + float(np.log(np.sum(np.exp(row - m))))


def test_batched_log_escape_rates_dense_and_ragged():
    rng = np.random.default_rng(42)
    dense = rng.uniform(-50.0, 20.0, size=(32, 24))
    dense[5, :] = np.linspace(-800.0, 150.0, 24)
    got_dense, receipt_dense = batched_log_escape_rates(
        dense, rtol=1e-12, return_receipt=True
    )
    ref_dense = np.array([_ref_logsumexp(r) for r in dense])
    np.testing.assert_allclose(got_dense, ref_dense, rtol=1e-12, atol=1e-12)
    if WEAVE_BACKEND == "rgweave":
        assert receipt_dense is not None
        assert len(receipt_dense["items"]) == 32

    ragged = [rng.uniform(-40.0, 10.0, size=6 + (i % 19) * 3) for i in range(40)]
    ragged[11] = np.array([-900.0, -500.0, 220.0, 220.0 - 1e-8])
    got_rag, receipt_rag = batched_log_escape_rates(
        ragged, rtol=1e-12, return_receipt=True
    )
    ref_rag = np.array([_ref_logsumexp(r) for r in ragged])
    np.testing.assert_allclose(got_rag, ref_rag, rtol=1e-12, atol=1e-12)
    if WEAVE_BACKEND == "rgweave":
        assert receipt_rag is not None
        assert len(receipt_rag["items"]) == 40


def test_batched_harmonic_classical_log_rates_matches_scalar():
    reactants = [
        np.array([150.0, 420.0, 980.0, 1620.0]),
        np.array([85.0, 210.0, 510.0, 890.0, 1450.0, 3100.0]),
        np.array([120.0, 340.0, 760.0]),
    ]
    saddles = [
        np.array([-320.0, 410.0, 960.0, 1610.0]),
        np.array([-180.0, 205.0, 505.0, 880.0, 1445.0, 3095.0]),
        np.array([-450.0, 330.0, 755.0]),
    ]
    barriers = np.array([0.45, 0.82, 0.31])
    temp_k = 300.0

    got, receipt = batched_harmonic_classical_log_rates(
        reactants, saddles, barriers, temp_k, rtol=1e-12, return_receipt=True
    )
    ref = np.array(
        [
            float(harmonic_log_rates(r, s, float(b), temp_k).classical)
            for r, s, b in zip(reactants, saddles, barriers, strict=True)
        ]
    )
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
    if WEAVE_BACKEND == "rgweave":
        assert receipt is not None
        assert len(receipt["items"]) == 3


def test_balance_kinetic_campaigns_reduces_skew():
    costs = np.array([(k + 1) ** 2 for k in range(40)], dtype=np.float64)
    owners = balance_kinetic_campaigns(costs, 4)
    assert owners.shape == (40,)
    worker_loads = np.array([costs[owners == w].sum() for w in range(4)])
    imbalance = float(worker_loads.max() / worker_loads.mean())
    assert imbalance < 1.05


def test_batched_log_escape_rates_rejects_nonfinite():
    with pytest.raises(ValueError, match="finite"):
        batched_log_escape_rates([np.array([1.0, np.nan])])
