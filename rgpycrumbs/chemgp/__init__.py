# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT

"""ChemGP plotting and I/O utilities (compatibility re-exports).

Parsing and plotting live in **chemparseplot**. This package re-exports them
for backward compatibility. Prefer::

    from chemparseplot.plot.chemgp import plot_surface_contour
    from chemparseplot.parse.chemgp_hdf5 import read_h5_points

The CLI entry point remains ``plot_gp.py`` (PEP 723, dispatched by
``rgpycrumbs.cli``).
"""

from __future__ import annotations

import warnings
from importlib import import_module

warnings.warn(
    "rgpycrumbs.chemgp library re-exports are deprecated; import from "
    "chemparseplot.plot.chemgp / chemparseplot.parse.chemgp_hdf5 instead. "
    "The plot_gp CLI under rgpycrumbs remains supported.",
    DeprecationWarning,
    stacklevel=2,
)

_ALIASES = {
    "plot_convergence": "plot_convergence_curve",
    "plot_fps": "plot_fps_projection",
    "plot_gp_quality": "plot_gp_progression",
    "plot_nll": "plot_nll_landscape",
    "plot_profile": "plot_energy_profile",
    "plot_rff": "plot_rff_quality",
    "plot_sensitivity": "plot_hyperparameter_sensitivity",
    "plot_surface": "plot_surface_contour",
    "plot_trust": "plot_trust_region",
    "plot_variance": "plot_variance_overlay",
}

_EXPORTS = [
    "detect_clamp",
    "plot_convergence",
    "plot_convergence_curve",
    "plot_energy_profile",
    "plot_fps",
    "plot_fps_projection",
    "plot_gp_progression",
    "plot_gp_quality",
    "plot_hyperparameter_sensitivity",
    "plot_nll",
    "plot_nll_landscape",
    "plot_profile",
    "plot_rff",
    "plot_rff_quality",
    "plot_sensitivity",
    "plot_surface",
    "plot_surface_contour",
    "plot_trust",
    "plot_trust_region",
    "plot_variance",
    "plot_variance_overlay",
    "read_h5_grid",
    "read_h5_metadata",
    "read_h5_path",
    "read_h5_points",
    "read_h5_table",
    "save_plot",
]
__all__ = list(_EXPORTS)


def __dir__():
    return sorted(set(globals()).union(_EXPORTS))


def __getattr__(name: str):
    """Load the requested HDF5 reader or plotting helper independently.

    Collecting a standalone command needs neither optional dependency.
    """
    if name not in _EXPORTS:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    target = _ALIASES.get(name, name)
    module = (
        "chemparseplot.parse.chemgp_hdf5"
        if target.startswith("read_h5_")
        else "chemparseplot.plot.chemgp"
    )
    try:
        value = getattr(import_module(module), target)
    except ImportError as exc:
        msg = f"{name} requires {module}. Install chemparseplot[plot,neb] and pandas."
        raise ImportError(msg) from exc
    globals()[name] = value
    return value
}
