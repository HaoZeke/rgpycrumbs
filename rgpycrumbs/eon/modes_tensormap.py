#!/usr/bin/env python3
"""Normal modes from an eOn Hessian job as paired metatensor TensorMaps.

.. versionadded:: 1.11.0

eOn's Hessian job writes ``modes.con``: one frame per eigenvalue of the
mass-weighted Hessian, lowest first, with the unit Cartesian mode in the
readcon ``displacements`` section and ``mode_eigenvalue``, ``hbar_omega`` and
``wavenumber`` in the frame metadata. TensorMap blocks must share sample dimensions.
The two tables use different samples and share a mode index, so they travel
as a pair of independently loadable maps, ``modes.mts`` and
``modes.spectrum.mts``.

- key ``block=0``, the modes: samples ``atom``, components ``xyz``,
  properties ``mode``. Values in Angstrom, each mode of unit norm.
- key ``block=1``, the spectrum: samples ``mode``, properties ``quantity``,
  where quantity 0 is the eigenvalue in eV / (Angstrom**2 amu), 1 is hbar
  omega in eV and 2 is the wavenumber in cm**-1. An imaginary mode reads
  negative in 1 and 2.
"""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "click",
#   "numpy",
#   "chemparseplot>=1.13.0,<2",
#   "readcon>=0.17.1",
#   "metatensor-core>=0.1",
#   "rgpycrumbs",
# ]
# [tool.uv.sources]
# rgpycrumbs = { git = "https://github.com/HaoZeke/rgpycrumbs", rev = "6a001fce5a7b4fb6e90021b714a47724117c932a" }
# ///

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from metatensor import TensorMap

import click
import numpy as np

from rgpycrumbs import please_cite

log = logging.getLogger(__name__)

#: Spectrum columns, in the order of the ``quantity`` property.
QUANTITIES = ("mode_eigenvalue", "hbar_omega", "wavenumber")


def read_modes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Modes ``(n_atoms, 3, n_modes)`` and spectrum ``(n_modes, 3)``."""
    from chemparseplot.parse.eon.con_io import read_con_frames  # noqa: PLC0415

    frames = read_con_frames(path)
    if not frames:
        msg = f"{path} holds no frames"
        raise ValueError(msg)
    modes, spectrum = [], []
    for k, frame in enumerate(frames):
        disp = frame.disp
        if disp is None:
            msg = f"frame {k} of {path} has no displacements section"
            raise ValueError(msg)
        md = frame.metadata
        missing = [q for q in QUANTITIES if q not in md]
        if missing:
            msg = f"frame {k} of {path} lacks {', '.join(missing)}"
            raise ValueError(msg)
        modes.append(np.asarray(disp, dtype=np.float64))
        spectrum.append([float(md[q]) for q in QUANTITIES])
    shapes = {m.shape for m in modes}
    if len(shapes) != 1:
        msg = f"frames of {path} differ in atom count: {sorted(shapes)}"
        raise ValueError(msg)
    return np.stack(modes, axis=-1), np.asarray(spectrum)


@dataclass(frozen=True)
class ModeMaps:
    """Atom displacements and mode spectra linked by the mode labels."""

    displacements: TensorMap
    spectrum: TensorMap

    def block(self, block: int):
        """Select the displacement (0) or spectrum (1) block."""
        if block not in (0, 1):
            raise KeyError(block)
        return (self.displacements, self.spectrum)[block].block(block=block)

    @staticmethod
    def paths(output: Path) -> tuple[Path, Path]:
        """Resolve the displacement and companion spectrum filenames."""
        path = Path(output)
        if path.suffix != ".mts":
            path = path.with_name(path.name + ".mts")
        return path, path.with_suffix(".spectrum.mts")

    def save(self, output: Path) -> tuple[Path, Path]:
        """Write each map in the native metatensor format."""
        import metatensor

        path, companion = self.paths(output)
        metatensor.save(str(path), self.displacements)
        metatensor.save(str(companion), self.spectrum)
        return path, companion

    @classmethod
    def load(cls, output: Path) -> ModeMaps:
        """Read a pair and verify the shared mode axis."""
        import metatensor

        path, companion = cls.paths(output)
        result = cls(metatensor.load(str(path)), metatensor.load(str(companion)))
        if result.block(0).properties != result.block(1).samples:
            msg = f"Mode labels differ between {path} and {companion}"
            raise ValueError(msg)
        please_cite("metatensor")
        return result


def modes_tensormap(modes: np.ndarray, spectrum: np.ndarray) -> ModeMaps:
    """Construct two native maps with matching mode labels."""
    from metatensor import Labels, TensorBlock, TensorMap  # noqa: PLC0415

    modes = np.asarray(modes, dtype=np.float64)
    spectrum = np.asarray(spectrum, dtype=np.float64)
    if modes.ndim != 3 or modes.shape[1] != 3 or not modes.size:
        msg = "Expected nonempty modes with shape (atoms, 3, modes)"
        raise ValueError(msg)
    n_atoms, _, n_modes = modes.shape
    if spectrum.shape != (n_modes, len(QUANTITIES)):
        msg = f"Expected one spectrum row per mode with columns {QUANTITIES}"
        raise ValueError(msg)
    if not np.isfinite(modes).all() or not np.isfinite(spectrum).all():
        msg = "Mode displacements and frequencies must be finite"
        raise ValueError(msg)
    mode_labels = Labels(["mode"], np.arange(n_modes, dtype=np.int32)[:, None])
    displacement = TensorBlock(
        values=np.ascontiguousarray(modes),
        samples=Labels(["atom"], np.arange(n_atoms, dtype=np.int32)[:, None]),
        components=[Labels(["xyz"], np.arange(3, dtype=np.int32)[:, None])],
        properties=mode_labels,
    )
    values = TensorBlock(
        values=np.ascontiguousarray(spectrum),
        samples=mode_labels,
        components=[],
        properties=Labels(
            ["quantity"], np.arange(len(QUANTITIES), dtype=np.int32)[:, None]
        ),
    )
    maps = ModeMaps(
        TensorMap(Labels(["block"], np.array([[0]], dtype=np.int32)), [displacement]),
        TensorMap(Labels(["block"], np.array([[1]], dtype=np.int32)), [values]),
    )
    please_cite("metatensor")
    return maps


@click.command()
@click.argument("modes_con", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path),
    default=Path("modes.mts"),
    show_default=True,
    help="Displacements file. The spectrum uses the sibling .spectrum.mts file.",
)
def main(modes_con, output):
    """Write the normal modes in MODES_CON as paired metatensor TensorMaps."""

    logging.basicConfig(level="INFO", format="%(message)s")
    modes, spectrum = read_modes(modes_con)
    path, companion = modes_tensormap(modes, spectrum).save(output)
    log.info(
        "%d modes of %d atoms to %s and %s, lowest %.3f cm^-1",
        modes.shape[2],
        modes.shape[0],
        path,
        companion,
        spectrum[0, 2],
    )


if __name__ == "__main__":
    main()
