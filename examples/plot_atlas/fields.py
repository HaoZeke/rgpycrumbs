"""A DMC sample, a periodic HILLS example and the Müller–Brown surface."""

import numpy as np
from chemparseplot.parse.plumed import calculate_fes_from_hills
from layout import MONO, OCEAN, Page, ease, rotate
from matplotlib.collections import PolyCollection
from matplotlib.colors import LightSource
from paths import trace


def diffusion(data, t, dpi, progress, *, light=True):
    page = Page(
        8,
        "Diffusion Monte Carlo",
        "chemparseplot   /   QMCPACK",
        dpi,
        light=light,
        progress=progress,
    )
    series = data.diffusion
    x, energy, walkers = series.index, series.energy, series["NumOfWalkers"]
    i = round((len(x) - 1) * ease(t, 0.02, 0.92))
    page.title(0.054, 0.83, "A population of walkers", 42)
    page.text(0.943, 0.782, f"{len(x)} recorded steps", 16, page.mute, ha="right")
    for j, (values, label, hue, limits) in enumerate(
        [
            (energy, "Local energy  /  Eₕ", page.a, (-17.32, -17.23)),
            (walkers, "Walkers", page.b, (900, 1340)),
        ]
    ):
        y = 0.456 - j * 0.28
        page.text(0.055, y + 0.157, label, 16, page.mute)
        value = f"{values[i]:.4f}".replace("-", "−") if not j else f"{values[i]:,.0f}"
        page.text(0.055, y + 0.068, value, 25, hue, family=MONO)
        ax = page.plot((0.31, y, 0.623, 0.218), "Step" if j else "", nx=6, ny=3)
        ax.set(xlim=(-0.6, len(x) - 0.4), ylim=limits, xticks=[0, 5, 10, 15, 20, 25, 31])
        if not j:
            ax.tick_params(labelbottom=False)
        else:
            ax.vlines(x, limits[0], values, color=hue, alpha=0.16, lw=8)
        ax.axvline(x[i], color=page.mute, ls="--", lw=1.1)
        trace(ax, x, values, i, hue)
    return page


def torus(page, t, result, scale):
    """Wrap the two angular axes around a torus at the actual grid values."""
    idx = np.r_[np.arange(0, len(result.x) - 1, 3), len(result.x) - 1]
    u, v = np.meshgrid(result.x[idx], result.y[idx], indexing="ij")
    r = 2.0 + 0.87 * np.cos(v)
    # Turn successive longitudes towards the camera without closing the hole.
    spin = np.deg2rad(40 + 125 * t)
    xyz = np.stack(
        [r * np.cos(u + spin), r * np.sin(u + spin), 0.87 * np.sin(v)], axis=-1
    )
    view = rotate(xyz.reshape(-1, 3), 0, 42, -23).reshape(xyz.shape)
    faces = np.stack([view[:-1, :-1], view[1:, :-1], view[1:, 1:], view[:-1, 1:]], axis=2)
    normals = np.cross(faces[:, :, 1] - faces[:, :, 0], faces[:, :, 3] - faces[:, :, 0])
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    colors = OCEAN(-result.fes[np.ix_(idx[:-1], idx[:-1])] / scale)[..., :3]
    lighting = (normals @ np.array([-0.32, 0.46, 0.83])).clip(0, 1)
    colors = (
        colors * (0.67 + 0.33 * lighting[..., None]) + 0.24 * lighting[..., None] ** 3
    )
    xy = faces.reshape(-1, 4, 3)
    order = np.argsort(xy[:, :, 2].mean(axis=-1))
    patch = PolyCollection(
        xy[order, :, :2],
        facecolors=colors.reshape(-1, 3)[order].clip(0, 1),
        edgecolors="face",
        linewidths=0.42,
        rasterized=True,
    )
    ax = page.box((0.051, 0.105, 0.314, 0.445))
    ax.set_aspect("equal")
    ax.set(xlim=(-3.02, 3.02), ylim=(-2.94, 2.94))
    ax.add_collection(patch)


def hills(data, t, dpi, progress, *, light=False):
    page = Page(
        9,
        "Periodic coordinates",
        "chemparseplot   /   PLUMED   /   synthetic HILLS",
        dpi,
        light=light,
        progress=progress,
    )
    hills_input, scale = data.bias
    centers = hills_input["hillsfile"][:, 1:3]
    count = 1 + round((len(centers) - 1) * ease(t, 0, 0.89))
    result = calculate_fes_from_hills(hills_input, imax=count, npoints=192)
    page.title(0.054, 0.817, "The edges meet", 42)
    page.text(
        0.055,
        0.62,
        "Each angle wraps at ±π. A hill on\none edge also contributes across it.",
        17,
    )
    torus(page, t, result, scale)
    page.text(
        0.055, 0.083, f"{count:02d} / {len(centers)} hills", 15, page.a, family=MONO
    )
    ax = page.plot((0.408, 0.154, 0.417, 0.685))
    ticks = [-np.pi, 0, np.pi]
    ax.set_xticks(ticks, ["−π", "0", "π"])
    ax.set_yticks(ticks, ["−π", "0", "π"])
    ax.grid(False)
    ax.set_xlabel("First angle", color=page.mute)
    ax.set_ylabel("Second angle", color=page.mute)
    values = -result.fes.T
    shown = ax.imshow(
        values,
        origin="lower",
        extent=[-np.pi, np.pi] * 2,
        cmap=OCEAN,
        vmin=0,
        vmax=scale,
        interpolation="bilinear",
    )
    ax.contour(
        result.x,
        result.y,
        values,
        levels=np.arange(1, scale, 2),
        colors="#eefcff",
        linewidths=0.68,
        alpha=0.56,
    )
    ax.scatter(
        *centers[:count].T, s=12, c="white", alpha=0.68, edgecolor="#18354b", lw=0.5
    )
    ax.scatter(
        *centers[count - 1], s=85, facecolor=page.b, edgecolor="white", linewidth=1.4
    )
    bar = page.fig.colorbar(shown, cax=page.fig.add_axes((0.856, 0.155, 0.013, 0.683)))
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=page.mute, labelsize=13, length=0, pad=5)
    bar.set_label("Bias  /  hill height", color=page.mute, size=15, labelpad=9)
    return page


def potential(data, t, dpi, progress, *, light=False):
    page = Page(
        10,
        "Gradient descent",
        "rgpycrumbs   /   Müller–Brown potential",
        dpi,
        light=light,
        progress=progress,
    )
    x, y, z, (minima, saddles, branches) = data.potential
    page.title(0.054, 0.817, "Two saddles,\nthree valleys", 45)
    page.text(
        0.055, 0.497, "A step to either side of a saddle\nsends the path downhill.", 17
    )
    page.key(0.055, 0.365, "Descent paths", page.d)
    page.key(0.055, 0.295, "Energy contours", page.a)
    page.text(0.055, 0.16, "Contour interval   10 units", 15, page.mute)
    page.text(0.055, 0.092, "Dimensionless coordinates", 14, page.mute)
    ax = page.plot((0.407, 0.128, 0.522, 0.709))
    ax.grid(False)
    lamp = LightSource(azdeg=312, altdeg=45)
    relief = lamp.shade(
        z,
        OCEAN,
        vert_exag=0.006,
        dx=x[1] - x[0],
        dy=y[1] - y[0],
        vmin=-150,
        vmax=86,
        blend_mode="soft",
    )
    ax.imshow(relief, origin="lower", extent=[x[0], x[-1], y[0], y[-1]], aspect="equal")
    ax.contour(
        x,
        y,
        z,
        levels=np.arange(-140, 90, 10),
        colors="#b5fff0",
        linewidths=0.65,
        linestyles="solid",
        alpha=0.46,
    )
    for branch in branches:
        end = 2 + round(ease(t, 0.05, 0.83) * (len(branch) - 2))
        points = branch[:end]
        ax.plot(*points.T, lw=5, color="#092630")
        ax.plot(*points.T, lw=2.6, color=page.d)
        ax.scatter(*points[-1], c=page.d, s=50, zorder=6)
    for points, marker, color in [(minima, "o", page.ink), (saddles, "D", page.b)]:
        ax.scatter(
            *points.T, marker=marker, s=96, c=color, edgecolor="#092630", lw=1.8, zorder=7
        )
    return page
