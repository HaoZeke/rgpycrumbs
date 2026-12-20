"""Plates for topology, packing and the measured probability of reaching a basin."""

import numpy as np
from layout import MONO, PROB, SERIF, Page, ease, rotate
from matplotlib.colors import to_rgb
from matplotlib.patches import RegularPolygon
from scipy.ndimage import gaussian_filter


def cage(data, t, dpi, progress, *, light=False):
    page = Page(
        1,
        "Ring topology",
        "chemparseplot   /   d-SEAMS   /   ASE",
        dpi,
        light=light,
        progress=progress,
    )
    points, report = data.cage
    page.title(0.054, 0.81, "How carbon\ncloses a cage", 55)
    page.text(0.056, 0.49, "60 atoms joined by 90 bonds", 20, page.mute)
    for i, (n, name, color) in enumerate(
        [(5, "pentagons", page.d), (6, "hexagons", page.a)]
    ):
        y = 0.36 - 0.12 * i
        icon = page.box((0.053, y - 0.04, 0.045, 0.08))
        icon.add_patch(
            RegularPolygon((0.5, 0.5), n, radius=0.46, facecolor=color, edgecolor="none")
        )
        page.text(0.115, y, str(report.census[n]), 34, color, family=SERIF)
        page.text(0.184, y, name, 21)
    page.text(0.056, 0.092, "C₆₀     /     1.65 Å bond cutoff", 14, page.mute)
    ax = page.box((0.456, 0.02, 0.495, 0.875))
    ax.set_aspect("equal")
    ax.set(xlim=(-3.94, 3.94), ylim=(-3.94, 3.94))
    xyz = rotate(points, -16 + 102 * t, 14 + 14 * np.sin(t * np.pi), 10 * t)
    # The faces of this convex cage point outwards. A perspective camera
    # sees a face when the outward normal points towards its position.
    camera = 18.0
    xy = xyz[:, :2] * camera / (camera - xyz[:, 2, None])
    faces = []
    for loop in report.rings:
        vertices = xyz[list(loop)]
        center = vertices.mean(axis=0)
        normal = np.cross(vertices[1] - vertices[0], vertices[-1] - vertices[0])
        normal *= np.sign(normal @ center) / np.linalg.norm(normal)
        if normal @ (np.array([0, 0, camera]) - center) <= 0:
            continue
        pigment = np.array(to_rgb(page.d if len(loop) == 5 else page.a))
        incidence = max(0, normal @ [-0.46, 0.61, 0.64])
        shade = 0.29 + 0.70 * incidence
        color = np.clip(pigment * shade + incidence**12 * 0.18, 0, 1)
        faces.append((center[2], list(loop), color))
    visible = sorted({i for _, loop, _ in faces for i in loop})
    for _, loop, color in sorted(faces, key=lambda face: face[0]):
        ring = xy[loop]
        ax.fill(*ring.T, color=color, ec="#09242c", lw=2.2, joinstyle="round")
        inset = ring * 0.89 + ring.mean(axis=0) * 0.11
        ax.fill(*inset.T, fc="none", ec="#ffffff", alpha=0.32, lw=0.9)
    ax.scatter(*xy[visible].T, s=68, c="#09242c", zorder=4)
    ax.scatter(*xy[visible].T, s=18, c="#effefb", zorder=5)
    return page


def packing(data, t, dpi, progress, *, light=True):
    page = Page(
        2,
        "Lennard-Jones clusters",
        "landfold   /   chemparseplot",
        dpi,
        light=light,
        progress=progress,
    )
    page.title(0.054, 0.841, "One cluster, two packings", 43)
    page.text(0.944, 0.79, "38 sites    /    same scale", 15, page.mute, ha="right")
    for i, (xyz, value) in enumerate(data.clusters):
        x = 0.279 + 0.445 * i
        label = ("Truncated octahedron", "Incomplete icosahedron")[i]
        rotated = rotate(xyz, 12 + t * 88, 23 + 15 * np.sin(np.pi * t), 8)
        page.atoms(
            (x - 0.177, 0.135, 0.354, 0.605),
            rotated,
            5.13,
            ("#4ec3bb", "#ff9470")[i],
            0.526,
        )
        page.text(x, 0.115, label, 22, family=SERIF, ha="center")
        page.text(
            x,
            0.058,
            f"E / ε  =  {value:.3f}".replace("-", "−"),
            15,
            (page.a, page.b)[i],
            family=MONO,
            ha="center",
        )
    return page


def committor(data, t, dpi, progress, *, light=False):
    page = Page(
        3,
        "Projection",
        "landfold   /   LJ38   /   3,451 structures",
        dpi,
        light=light,
        progress=progress,
    )
    xy, q = data.committor
    balanced = (q >= 0.4) & (q <= 0.6)
    page.title(0.054, 0.818, "Which basin\ncomes first?", 50)
    page.text(0.055, 0.50, f"{balanced.sum()} of {len(q):,}", 32, page.d, family=SERIF)
    page.text(
        0.055, 0.402, "frames have a probability of 40–60%\nof reaching B before A.", 17
    )
    page.text(0.055, 0.25, "Measured probability of reaching B first", 14, page.mute)
    key = page.box((0.055, 0.196, 0.30, 0.021))
    key.imshow(np.linspace(0, 1, 200)[None, :], cmap=PROB, aspect="auto")
    for x, label, anchor in [
        (0.055, "0", "left"),
        (0.205, "0.5", "center"),
        (0.355, "1", "right"),
    ]:
        page.text(x, 0.163, label, 13, page.mute, ha=anchor)
    ax = page.box((0.386, 0.1, 0.56, 0.738))
    ax.set_aspect("equal")
    ax.set(xlim=(-11.2, 8.15), ylim=(-7.26, 8.06))
    count, x, y = np.histogram2d(*xy.T, bins=(128, 104))
    density = gaussian_filter(count.astype(float), 2)
    ax.contour(
        (x[:-1] + x[1:]) / 2,
        (y[:-1] + y[1:]) / 2,
        density.T,
        levels=[0.1, 0.4, 1, 2, 4],
        colors=page.mute,
        linewidths=1,
        alpha=0.48,
    )
    # Draw order is spatial to keep the reveal independent of simulation time.
    shown = xy[:, 0] <= np.quantile(xy[:, 0], 0.08 + 0.92 * ease(t, 0, 0.62))
    ax.scatter(
        *xy[shown].T,
        c=q[shown],
        cmap=PROB,
        s=14,
        vmin=0,
        vmax=1,
        alpha=0.9 if light else 0.74,
        edgecolors="#32465a" if light else "none",
        lw=0.3 if light else 0,
    )
    focus = shown & balanced
    ax.scatter(
        *xy[focus].T,
        c=q[focus],
        cmap=PROB,
        vmin=0,
        vmax=1,
        s=26,
        edgecolor="#172636",
        lw=0.6,
        alpha=ease(t, 0.52, 0.83),
    )
    page.text(
        0.68,
        0.063,
        "Sketch-map coordinates    /    200 landmarks",
        13,
        page.mute,
        ha="center",
    )
    return page
