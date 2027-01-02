#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Paired alternating A/B benchmark: per-state Python loop vs batched rgweave
Ragged Op::LogSumExp over heterogeneous AKMC escape-rate process tables."""

import statistics
import time

import numpy as np

from rgpycrumbs.weave import WEAVE_BACKEND, batched_log_escape_rates


def build_kmc_tables(n_states: int = 2048) -> list[np.ndarray]:
    rng = np.random.default_rng(12345)
    tables: list[np.ndarray] = []
    for i in range(n_states):
        t = i / max(n_states - 1, 1)
        n_proc = 8 + int((t * t) * 248)
        row = rng.uniform(-60.0, 25.0, size=n_proc)
        if i % 64 == 0:
            # High dynamic range / cancelling state requiring escalation
            row[:4] = np.array([180.0, 180.0 - 1e-10, -700.0, -500.0])
        tables.append(row)
    return tables


def run_python_loop(tables: list[np.ndarray]) -> tuple[float, np.ndarray]:
    t0 = time.perf_counter()
    out = np.empty(len(tables), dtype=np.float64)
    for i, row in enumerate(tables):
        m = float(np.max(row))
        out[i] = m + float(np.log(np.sum(np.exp(row - m))))
    return (time.perf_counter() - t0) * 1e3, out


def run_rgweave(tables: list[np.ndarray]) -> tuple[float, np.ndarray, dict | None]:
    t0 = time.perf_counter()
    out, receipt = batched_log_escape_rates(tables, rtol=1e-12, return_receipt=True)
    return (time.perf_counter() - t0) * 1e3, out, receipt


def main() -> None:
    assert WEAVE_BACKEND == "rgweave", f"expected rgweave backend, got {WEAVE_BACKEND}"
    tables = build_kmc_tables(2048)
    total_procs = sum(t.size for t in tables)

    # Warmup & numerical parity check
    _, ref = run_python_loop(tables)
    _, got, receipt = run_rgweave(tables)
    max_abs = float(np.max(np.abs(got - ref)))
    assert max_abs < 1e-11, f"max_abs={max_abs}"

    pairs = 9
    loop_ms: list[float] = []
    weave_ms: list[float] = []
    for p in range(pairs):
        if p % 2 == 0:
            t_a, _ = run_python_loop(tables)
            t_b, _, _ = run_rgweave(tables)
        else:
            t_b, _, _ = run_rgweave(tables)
            t_a, _ = run_python_loop(tables)
        loop_ms.append(t_a)
        weave_ms.append(t_b)

    med_loop = statistics.median(loop_ms)
    med_weave = statistics.median(weave_ms)
    speedup = med_loop / max(med_weave, 1e-9)
    escalated = sum(
        1 for it in (receipt or {}).get("items", []) if int(it.get("passes", 0)) > 0
    )

    print("=== rgpycrumbs + rgweave Paired A/B Ragged AKMC LogSumExp Benchmark ===")
    print(
        f"backend={WEAVE_BACKEND} states={len(tables)} total_processes={total_procs} "
        f"escalated={escalated}/{len(tables)} max_abs_err={max_abs:.2e}"
    )
    print(
        f"python_loop_ms={med_loop:.3f} | rgweave_ragged_ms={med_weave:.3f} | "
        f"speedup={speedup:.2f}x"
    )


if __name__ == "__main__":
    main()
