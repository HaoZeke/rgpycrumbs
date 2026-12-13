"""Observed gradients stay attached to their atoms through CON grouping."""

import json

import numpy as np
import pytest

pytestmark = pytest.mark.instanton


def test_orbit_export_preserves_interleaved_atoms(tmp_path):
    import readcon
    from ase import Atoms

    from rgpycrumbs.eon.molecular_instanton_rate import export_observed_ring

    atoms = Atoms("HOH")
    ring = np.arange(36, dtype=float).reshape(4, 3, 3) / 8
    grads = ring + 3.125
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        "".join(
            json.dumps(
                {
                    "request": i + 1,
                    "positions_angstrom": pos.ravel().tolist(),
                    "gradient_eV_per_angstrom": grad.ravel().tolist(),
                    "energy_eV": i / 2,
                }
            )
            + "\n"
            for i, (pos, grad) in enumerate(zip(ring, grads, strict=True))
        )
    )
    level = {
        "level": 1,
        "evaluation_counts": {"surface_calls": {"total": 4, "rate": 4}},
        "reference_energy": -2.0,
        "controls": {"hbar": 0.06466, "boltzmann": 8.6173e-5},
        "rate": {
            "period": 2.0,
            "temperature": 323.0,
            "beads": 4,
            "negative_modes": 1,
            "modes": 29,
            "log_k_times_Zr": -1.0,
            "replica_clock": "quadrature",
            "method": "hqtst_rate_interpolated_hessian",
        },
    }
    out = tmp_path / "observed.con"
    export_observed_ring(out, level, atoms, ring, trace, len(ring), {"trace": trace})
    frames = list(readcon.iter_con(str(out)))
    assert [f.metadata["frame_index"] for f in frames] == list(range(len(ring)))
    for i, frame in enumerate(frames):
        observed = frame.metadata["lineb_orbit"]
        ids = observed["mobile_atom_ids"]
        assert ids == [a.atom_id for a in frame.atoms]
        np.testing.assert_array_equal(frame.xyz, ring[i, ids])
        np.testing.assert_array_equal(
            observed["gradients_eV_per_angstrom"], grads[i, ids]
        )
