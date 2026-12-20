# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Typed records for NEB / saddle data.

This module holds the canonical definitions. chemparseplot imports its
parsers' records from here.

.. versionchanged:: 1.14.0
   The module no longer tries ``chemparseplot.basetypes`` first. Only the
   0.x chemparseplot releases have it, so the import loaded chemparseplot
   and then failed.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, slots=True)
class nebpath:
    norm_dist: float
    arc_dist: float
    energy: float


@dataclass(frozen=True, slots=True)
class nebiter:
    iteration: int
    nebpath: nebpath


@dataclass
class DimerOpt:
    saddle: str = "dimer"
    rot: str = "lbfgs"
    trans: str = "lbfgs"


@dataclass
class SpinID:
    mol_id: int
    spin: str


@dataclass
class MolGeom:
    pos: np.ndarray
    energy: float
    forces: np.ndarray


@dataclass
class SaddleMeasure:
    pes_calls: int = 0
    iter_steps: int = 0
    tot_time: float = field(default_factory=lambda: datetime.timedelta(0).total_seconds())
    saddle_energy: float = np.nan
    saddle_fmax: float = np.nan
    success: bool = False
    method: str = "not run"
    dimer_rot: str = "n/a"
    dimer_trans: str = "n/a"
    init_energy: float = np.nan
    barrier: float = np.nan
    mol_id: float = np.nan
    spin: str = "unknown"
    scf: float = np.nan
    termination_status: str = "not set"


__all__ = [
    "DimerOpt",
    "MolGeom",
    "SaddleMeasure",
    "SpinID",
    "nebiter",
    "nebpath",
]
