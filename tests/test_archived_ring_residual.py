import json

import numpy as np
import pytest

pytestmark = pytest.mark.interpolation


def test_coordinate_match_precedence_and_undefined_turning_direction(tmp_path):
    from rgpycrumbs.eon.archived_ring_residual import archived_ring_report

    ring = np.zeros((3, 1, 3))
    ring[:, 0, 0] = [0.0, 0.21, 0.5]
    rows = [
        {"positions_angstrom": [x, 0, 0], "gradient_eV_per_angstrom": [g, 0, 0]}
        for x, g in [(0.0, 0), (1e-12, 1), (0.21 + 1e-12, 2), (0.5, 3)]
    ]
    journal = tmp_path / "observations.jsonl"
    journal.write_text("\n".join(map(json.dumps, rows)))
    report = archived_ring_report(
        {"temperature": 120.0, "full_period": 2.0}, ring, [1.0], [journal]
    )
    assert report["coordinate_matches"] == {"exact": 2, "rounded": 1}
    assert report["turning_bead_parallel_over_gradient"] is None
    assert report["turning_bead_perpendicular_over_gradient"] is None
    assert report["period_source"] == "full_period"
    assert report["max_force_eV_per_angstrom"] > 0
    ring[0, 0, 0] = 2e-12
    with pytest.raises(ValueError, match="2 rounded matches"):
        archived_ring_report({"temperature": 120.0}, ring, [1.0], [journal])
    ring[0, 0, 0] = 2.0
    with pytest.raises(ValueError, match="0 rounded matches"):
        archived_ring_report({"temperature": 120.0}, ring, [1.0], [journal])
    conflicting = dict(rows[0], gradient_eV_per_angstrom=[9, 0, 0])
    journal.write_text("\n".join(map(json.dumps, [*rows, conflicting])))
    with pytest.raises(ValueError, match="inconsistent gradients"):
        archived_ring_report({"temperature": 120.0}, ring, [1.0], [journal])
