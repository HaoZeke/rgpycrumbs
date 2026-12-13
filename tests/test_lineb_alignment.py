# SPDX-License-Identifier: MIT
"""Analytic action and force checks for a stretching, rotating dimer."""

import hashlib
import json
from math import hypot, sqrt

import numpy as np
import pytest
from click.testing import CliRunner

from rgpycrumbs.eon.lineb_alignment import action_drive, main

pytestmark = pytest.mark.pure


def _stretch():
    # The half bond lengths are 1, 2 and 3. Each frame has a different origin.
    # A quarter turn in the middle image rotates the gradient with the molecule.
    return [
        {
            "request": 10,
            "positions_angstrom": [[-1, 0, 0], [1, 0, 0]],
            "gradient_eV_per_angstrom": [[0, 1, 0], [0, -1, 0]],
            "energy_eV": -1.0,
        },
        {
            "request": 11,
            "positions_angstrom": [[4, 1, 2], [4, 5, 2]],
            "gradient_eV_per_angstrom": [[-1, 0, 0], [1, 0, 0]],
            "energy_eV": 0.0,
        },
        {
            "request": 12,
            "positions_angstrom": [[0, -1, 5], [6, -1, 5]],
            "gradient_eV_per_angstrom": [[0, 1, 0], [0, -1, 0]],
            "energy_eV": 1.0,
        },
    ]


def test_rotated_stretch_and_reverse_have_the_same_action(tmp_path):
    """Two equal chords of length sqrt(2) with a purely rotational force."""
    rows = _stretch()
    reverse = [dict(row, request=20 + i) for i, row in enumerate(reversed(rows))]
    ledger = tmp_path / "observations.jsonl"
    ledger.write_text("".join(json.dumps(row) + "\n" for row in rows + reverse))
    result = CliRunner().invoke(
        main,
        [
            str(ledger),
            "--images",
            "3",
            "--mass",
            "1",
            "--mass",
            "1",
            "--target-energy",
            "0",
            "--width",
            "0.25",
            "--spring",
            "2",
            "--endpoint-kappa",
            "3",
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["ledger_sha256"] == hashlib.sha256(ledger.read_bytes()).hexdigest()
    assert report["additional_surface_requests"] == 0
    assert [b["requests"] for b in report["batches"]] == [[10, 12], [20, 22]]
    low, high = (sqrt(hypot(1, 0.25) + sign) for sign in (-1, 1))
    expected = sqrt(2) * (low + 2 * sqrt(0.25) + high) / 2
    for batch, sign in zip(report["batches"], [1, -1], strict=True):
        for key in ("first_image", "adjacent_images"):
            values = batch[key]
            assert values["action"] == pytest.approx(expected, rel=1e-13)
            assert values["interior"] == [values["maximum"]]
            middle = values["maximum"]
            assert middle["image"] == 1
            assert middle["perpendicular"] == pytest.approx(2, abs=1e-13)
            assert middle["rotation"] == pytest.approx(2, abs=1e-13)
            assert middle["remainder"] == pytest.approx(0, abs=1e-13)
            assert middle["chord_rotation_after_nudging"] == pytest.approx(0, abs=1e-13)
            ends = values["endpoints"]
            assert [e["signed_equipotential_normal"] for e in ends] == [
                -3 * sign,
                3 * sign,
            ]
            for endpoint in ends:
                assert endpoint["equipotential_tangent"] == pytest.approx(2 * sqrt(2))
                assert endpoint["norm"] == pytest.approx(sqrt(17))
            assert values["endpoint_max"] == pytest.approx(sqrt(17))


def test_action_below_target_retains_the_small_positive_momentum():
    """For a large energy deficit, direct subtraction loses the entire action."""
    target = 1e9
    rows = _stretch()
    result = action_drive(rows, [1, 1], target, 0.25, adjacent=True)
    # sigma = width / sqrt(2 * deficit) to relative order (width / deficit)^2.
    momenta = [0.25 / sqrt(2 * (target - row["energy_eV"])) for row in rows]
    expected = sqrt(2) * (momenta[0] + 2 * momenta[1] + momenta[2]) / 2
    assert result["action"] == pytest.approx(expected, rel=1e-13, abs=0)


def test_alignment_rejects_an_undefined_direction():
    rows = _stretch()
    with pytest.raises(ValueError, match="atomic masses"):
        action_drive(rows, [0, 1], 0, 0.25, adjacent=False)
    with pytest.raises(ValueError, match="chords"):
        action_drive([rows[0], rows[0], rows[2]], [1, 1], 0, 0.25, adjacent=True)
    rows[0]["gradient_eV_per_angstrom"] = np.zeros((2, 3))
    with pytest.raises(ValueError, match="zero endpoint force"):
        action_drive(rows, [1, 1], 0, 0.25, True, spring=1, endpoint_kappa=1)
    for row in rows:
        row["energy_eV"] = 0.0
    with pytest.raises(ValueError, match="undefined interior"):
        action_drive(rows, [1, 1], 0, 0.25, adjacent=False)
