"""Measurements and structures from ORCA, eOn and paired GPRidge calculations."""

import numpy as np
from layout import MONO, SERIF, Page, ease, rotate


def trace(ax, x, y, i, color, *, fill=False):
    """Trace sample order without interpolating structures or inserting extrema."""
    ax.plot(x, y, color=color, lw=1.6, alpha=0.30)
    ax.plot(x[: i + 1], y[: i + 1], color=color, lw=2.6, marker="o", ms=4)
    if fill:
        ax.fill_between(x[: i + 1], y[: i + 1], 0, color=color, alpha=0.15)
    ax.scatter(
        x[i], y[i], s=130, color=color, edgecolor="#ffffff", linewidth=1.5, zorder=5
    )


def hydrogen(data, t, dpi, progress, *, light=True):
    page = Page(
        4,
        "Bond scan",
        "chemparseplot   /   ORCA   /   UHF · def2-SVP",
        dpi,
        light=light,
        progress=progress,
    )
    x, energy = data.hydrogen
    minimum = np.argmin(energy)
    i = round((len(x) - 1) * ease(t, 0.02, 0.91))
    page.title(0.054, 0.828, "Bringing two\nhydrogens together", 40)
    page.text(0.056, 0.58, f"Lowest sample at {x[minimum]:.3f} Å", 21, page.a)
    page.text(
        0.056,
        0.508,
        f"{len(x)} distances    /    {abs(x[1] - x[0]):.3f} Å apart",
        16,
        page.mute,
    )
    separation = x[i]
    # Camera distance follows the scan. Positions and radii share units.
    span = 1.65 + separation
    nuclei = np.array([[-separation / 2, 0, 0], [separation / 2, 0, 0]])
    page.atoms((0.10, 0.216, 0.274, 0.254), nuclei, span, ["#54b8bf", "#fe9068"], 0.285)
    half = 0.254 * (9 / 16) * separation / (2 * span)
    page.line(0.237 - half, 0.225, 0.237 + half, 0.225, page.mute)
    for center in (0.237 - half, 0.237 + half):
        page.line(center, 0.215, center, 0.235, page.mute)
    page.text(0.237, 0.167, f"{separation:.3f} Å", 19, family=MONO, ha="center")
    page.text(0.237, 0.10, "H–H distance", 14, page.mute, ha="center")
    ax = page.plot(
        (0.525, 0.186, 0.41, 0.561),
        "H–H distance  /  Å",
        "Energy above minimum  /  eV",
        nx=4,
        ny=4,
    )
    ax.set(xlim=(0, 7.85), ylim=(-1.5, 32.5), xticks=[0, 2, 4, 6], yticks=[0, 10, 20, 30])
    trace(ax, x, energy, i, page.a, fill=True)
    ax.scatter(x[minimum], 0, s=95, edgecolor=page.b, lw=2.4, facecolor="none", zorder=6)
    return page


def reaction(data, t, dpi, progress, *, light=False):
    page = Page(
        5,
        "Nudged elastic band",
        "rgpycrumbs   /   eOn   /   Diels–Alder",
        dpi,
        light=light,
        progress=progress,
    )
    profiles, frames = data.bands
    final = profiles[-1]
    i = round(ease(t, 0.0, 0.92) * (len(frames) - 1))
    page.title(0.054, 0.83, "Two bonds form", 46)
    page.text(0.056, 0.67, "Butadiene + ethene   →   cyclohexene", 18, page.mute)
    page.molecular_frame(
        (0.055, 0.175, 0.334, 0.49), frames[i], 7.95, (12 + 19 * t, 29, -19), (0, 1, 4, 5)
    )
    distance = [frames[i].get_distance(*pair) for pair in [(0, 4), (1, 5)]]
    page.text(
        0.223,
        0.137,
        f"{distance[0]:.2f} Å    /    {distance[1]:.2f} Å",
        19,
        page.b,
        family=MONO,
        ha="center",
    )
    page.text(0.223, 0.079, "Forming C–C distances", 14, page.mute, ha="center")
    ax = page.plot(
        (0.487, 0.183, 0.45, 0.55), "Path length  /  Å", "Relative energy  /  eV"
    )
    ax.set(
        xlim=(-0.12, 5.94), ylim=(-2.16, 2.74), xticks=np.arange(6), yticks=range(-2, 3)
    )
    for j, rows in enumerate(profiles[:-1]):
        ax.plot(rows[:, 1], rows[:, 2], lw=1.7, color=page.c, alpha=0.27 + j * 0.18)
    trace(ax, final[:, 1], final[:, 2], i, page.a)
    page.key(0.489, 0.811, "Steps 0, 5, 10", page.c)
    page.key(0.685, 0.811, "Step 14", page.a)
    page.text(
        0.936, 0.811, f"{i + 1:02d} / {len(final)}", 14, page.a, family=MONO, ha="right"
    )
    return page


def saddle(data, t, dpi, progress, *, light=True):
    page = Page(
        6,
        "Dimer search",
        "rgpycrumbs   /   eOn   /   GFN2-xTB",
        dpi,
        light=light,
        progress=progress,
    )
    run = data.saddle
    step, energy, curvature = (
        run.dat_df[k].to_numpy() for k in ("iteration", "delta_e", "eigenvalue")
    )
    i = round(ease(t, 0.04, 0.88) * (len(step) - 1))
    page.title(0.054, 0.82, "Ethane finds\na saddle", 44)
    page.molecular_frame(
        (0.051, 0.206, 0.304, 0.385), run.atoms_list[i], 4.64, (33, 25, 16 + 34 * t)
    )
    page.text(0.206, 0.158, f"{energy[-1]:.3f} eV", 27, page.a, family=SERIF, ha="center")
    page.text(0.206, 0.096, "Final rise from the minimum", 15, page.mute, ha="center")
    for j, (series, label, hue, limits) in enumerate(
        [
            (energy, "Energy change  /  eV", page.a, (-0.08, 1.46)),
            (curvature, "Curvature  /  eV Å⁻²", page.b, (-0.57, 2.32)),
        ]
    ):
        y = 0.552 - 0.37 * j
        page.text(0.425, y + 0.275, label, 16, hue, bold=True)
        ax = page.plot(
            (0.426, y, 0.508, 0.233), "Search iteration" if j else "", nx=4, ny=3
        )
        ax.set(xlim=(-0.8, 39), ylim=limits, xticks=[0, 10, 20, 30, 38])
        if not j:
            ax.tick_params(labelbottom=False)
        ax.axhline(0, color=page.mute, lw=0.95)
        ax.axvline(i, color=page.mute, alpha=0.45, lw=1.0, ls="--")
        trace(ax, step, series, i, hue)
    return page


def solvers(data, t, dpi, progress, *, light=False):
    page = Page(
        7,
        "Surrogate optimization",
        "rgpycrumbs   /   GPRidge   /   LJ5",
        dpi,
        light=light,
        progress=progress,
    )
    page.title(0.054, 0.84, "The cost of a path", 43)
    page.text(0.056, 0.673, "Force evaluations during optimization", 17, page.mute)
    runs = data.solvers
    peak = max(run[2]["oracle_calls"] for run in runs)
    ax = page.plot(
        (0.515, 0.184, 0.418, 0.425),
        "Fraction of path length",
        "Checked energy rise  /  eV",
        nx=4,
    )
    ax.set(xlim=(-0.035, 1.035), ylim=(-0.04, 0.68), xticks=[0, 0.25, 0.5, 0.75, 1])
    i = round((len(runs[1][1]) - 1) * ease(t, 0.04, 0.89))
    for j, (path, _, info) in enumerate(runs):
        label, color = [("NEB", page.d), ("GP-NEB", page.a)][j]
        y = 0.572 - j * 0.179
        page.text(0.056, y, label, 18)
        calls = info["oracle_calls"]
        page.text(0.385, y, str(calls), 25, color, family=MONO, ha="right")
        page.line(0.056, y - 0.062, 0.385, y - 0.062, page.mute, 6.5, 0.18)
        page.line(
            0.056,
            y - 0.062,
            0.056 + 0.329 * calls / peak * ease(t, 0, 0.55),
            y - 0.062,
            color,
            6.5,
        )
        ax.plot(
            path[:, 0] / path[-1, 0],
            path[:, 1] - path[0, 1],
            color=color,
            marker="o" if j else "s",
            ms=5 if j else 9,
            lw=2.2,
            ls="--" if j else "-",
        )
        page.text(0.057, y - 0.116, f"Barrier   {info['barrier_eV']:.4f} eV", 15, color)
    checks = runs[1][2]["validation_calls"]
    page.text(0.056, 0.136, f"Plus {checks} independent checks per band", 16, page.mute)
    page.text(0.056, 0.073, "One Lennard-Jones pentamer", 15, page.mute)
    page.atoms(
        (0.654, 0.632, 0.157, 0.247),
        rotate(runs[1][1][i].positions, 12 + 42 * t, 23, 18),
        3.2,
        "#7be1c8",
        0.515,
    )
    return page
