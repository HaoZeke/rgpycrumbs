#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "chemparseplot[neb,plot,xyzrender]>=1.20.0,<2", "matplotlib", "numpy",
#   "readcon", "readcon-db", "rgsafemath>=0.9", "scipy", "xyzrender>=0.4.1",
# ]
# ///
"""Follow the two forming C–C bonds through the Diels–Alder band.

Convert the four saved eOn iterations into a readcon-db corpus. Compare
the stored frames against the input and use the last band for the plot.
Run rgpycrumbs eon plt-neb on the corpus for the full energy surface.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from chemparseplot.parse.eon.legacy_band import read_legacy_neb_history
from chemparseplot.parse.eon.neb_history import read_neb_history, write_neb_corpus
from chemparseplot.plot.neb import plot_structure_strip
from chemparseplot.plot.reaction import changed_bonds
from chemparseplot.plot.theme import RUHI_DARK_THEME, save_web_pair
from rgsafemath import blue_norm2_rows
from xyzrender import build_config

DATA = Path(__file__).resolve().parents[2] / "docs/orgmode/tutorials/data/diels_alder"


def convert(directory: Path):
    """Keep the energy reference, bead order and atom identities of each band."""
    steps = read_legacy_neb_history(DATA, pbc=False)
    directory.mkdir(parents=True, exist_ok=False)
    corpus = write_neb_corpus(directory / "readcon.db", steps)
    bands = read_neb_history(corpus)
    for source, stored in zip(steps, bands, strict=True):
        np.testing.assert_array_equal(source.profile(), stored.profile())
        np.testing.assert_array_equal(source.energy, stored.energy)
        for a, b in zip(source.atoms, stored.atoms, strict=True):
            np.testing.assert_array_equal(a.positions, b.positions)
            np.testing.assert_array_equal(a.arrays["atom_id"], b.arrays["atom_id"])
    return bands[-1]


def draw(directory: Path) -> None:
    """Measure the gaps in three dimensions and mark the highest interior image."""
    last = convert(directory)
    atoms_list = last.atoms
    image, rc, energy, _, _ = last.profile()
    peak = 1 + int(np.argmax(energy[1:-1]))
    print(f"Band {last.band}, image {peak}, {rc[peak]:.3f} Å, {energy[peak]:.3f} eV")
    pairs = sorted(changed_bonds(atoms_list[0], atoms_list[-1], limit=2))
    a, b = np.asarray(pairs).T - 1
    xyz = np.array([atoms.positions for atoms in atoms_list])
    length = blue_norm2_rows(xyz[:, a] - xyz[:, b])

    def figure(theme):
        dark = theme == RUHI_DARK_THEME
        colours = ["#81e0de", "#ffa77d"] if dark else ["#005A70", "#AB421D"]
        fig, (ax, strip) = plt.subplots(
            2,
            1,
            figsize=(7, 5.4),
            dpi=240,
            layout="constrained",
            height_ratios=[1, 1.25],
        )
        ax.axvline(rc[peak], color=theme.edgecolor, ls=":", lw=1.3)
        ax.text(
            rc[peak] + 0.1,
            3.8,
            f"Image {peak}   ·   {energy[peak]:.3f} eV",
            color=theme.textcolor,
            va="top",
            fontsize=9,
        )
        for (i, j), y, style, colour in zip(
            pairs, length.T, ["o-", "s--"], colours, strict=True
        ):
            ax.plot(rc, y, style, color=colour, ms=4, label=f"C{i}–C{j}")
            ax.scatter(
                rc[peak],
                y[peak],
                marker=style[0],
                color=colour,
                edgecolor=theme.facecolor,
                s=65,
                zorder=5,
            )
        ax.set(xlabel="Path length (Å)", ylabel="C–C distance (Å)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower left", frameon=False)

        indices = [0, peak, len(image) - 1]
        names = ["Reactant", f"Image {peak}", "Product"]
        plot_structure_strip(
            strip,
            [atoms_list[k] for k in indices],
            labels=[
                f"{name}\n{length[k, 0]:.2f} Å  /  {length[k, 1]:.2f} Å"
                for name, k in zip(names, indices, strict=True)
            ],
            sublabel_weight="normal",
            label_fontsize=10,
            theme_color=theme.textcolor,
            rotation="principal",
            uniform_scale=True,
            renderer="xyzrender",
            xyzrender_config=(
                build_config("paton", bond_color=theme.edgecolor) if dark else "paton"
            ),
        )
        if not dark:
            fig.savefig(directory / "forming-bonds.pdf")
        return fig

    save_web_pair(figure, directory / "forming-bonds", dpi=180)
    fields = ",".join(f"C{i}_C{j}_A" for i, j in pairs)
    np.savetxt(
        directory / "forming-bonds.csv",
        np.column_stack((image, rc, energy, length)),
        fmt=["%d", "%.6f", "%.6f", "%.10f", "%.10f"],
        delimiter=",",
        header=f"image,path_A,energy_eV,{fields}",
        comments="",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="New directory for the corpus and figure"
    )
    draw(parser.parse_args().directory)
