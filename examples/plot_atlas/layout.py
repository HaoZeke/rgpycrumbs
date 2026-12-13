"""Drawing primitives shared by the print plates and the motion study."""

from functools import lru_cache

import matplotlib as mpl
import numpy as np
from chemparseplot.plot.spheres import render_spheres
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.spatial.transform import Rotation

SERIF = "STIXGeneral"
MONO = "DejaVu Sans Mono"
SANS = ["Atkinson Hyperlegible", "DejaVu Sans"]
mpl.rcParams.update(
    {
        "font.family": SANS,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
        "axes.formatter.useoffset": False,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }
)
OCEAN = LinearSegmentedColormap.from_list(
    "water", ["#16132e", "#36437e", "#147d95", "#25b5a3", "#ace7b8", "#ffe4a0"], N=512
)
PROB = LinearSegmentedColormap.from_list(
    "first", ["#568eff", "#7dcaee", "#fbf6d8", "#ffae6f", "#fd684b"]
)


def ease(t, start=0.0, end=1.0):
    """Cubic ease for the camera and tracing the plotted observations."""
    u = np.clip((t - start) / (end - start), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def rotate(xyz, yaw, pitch=0.0, roll=0.0):
    centered = xyz - np.mean(xyz, axis=0)
    return Rotation.from_euler("yxz", [yaw, pitch, roll], degrees=True).apply(centered)


@lru_cache(maxsize=2)
def background(light):
    """Off-axis pool of light, fixed in screen space."""
    y, x = np.mgrid[0:1:360j, 0:1:640j]
    r = np.exp(-((x - 0.77) ** 2 * 6 + (y - 0.37) ** 2 * 2.5))
    dark, bright = ("#f2eee5", "#fffcf4") if light else ("#061722", "#163845")
    return (1 - r[..., None]) * to_rgb(dark) + r[..., None] * to_rgb(bright)


class Page:
    """A fixed 16 by 9 inch page with normalized coordinates and point sizes."""

    def __init__(self, number, field, source, dpi, *, light=False, progress=None):
        self.light = light
        if light:
            self.ink, self.mute = "#0a2931", "#46646b"
            self.a, self.b, self.c, self.d = "#007773", "#c64825", "#7157a4", "#985912"
        else:
            self.ink, self.mute = "#fdfaf0", "#acc6cf"
            self.a, self.b, self.c, self.d = "#69ebd1", "#ff926e", "#c5afff", "#ffd77d"
        self.fig = Figure(figsize=(16, 9), dpi=dpi)
        FigureCanvasAgg(self.fig)
        self.fig.set_facecolor(background(light)[0, 0])
        bg = self.box((0, 0, 1, 1))
        bg.imshow(background(light), interpolation="bilinear", aspect="auto")
        self.text(0.054, 0.935, f"{number:02d} / 10", 13, self.a, family=MONO, bold=True)
        self.text(0.132, 0.935, field.upper(), 13, self.ink, bold=True)
        self.text(0.946, 0.935, source, 13, self.mute, ha="right")
        self.line(0.054, 0.898, 0.946, 0.898, self.mute, 0.7, 0.42)
        if progress is not None:
            self.line(0.054, 0.898, 0.054 + 0.892 * progress, 0.898, self.a, 1.6)

    def text(
        self,
        x,
        y,
        value,
        size,
        color=None,
        *,
        family=None,
        ha="left",
        va="center",
        bold=False,
        italic=False,
        **kwargs,
    ):
        return self.fig.text(
            x,
            y,
            value,
            fontsize=size,
            color=color or self.ink,
            ha=ha,
            va=va,
            family=family or SANS,
            weight="bold" if bold else "regular",
            style="italic" if italic else "normal",
            linespacing=1.05,
            **kwargs,
        )

    def title(self, x, y, title, size=47):
        self.text(x, y, title, size, family=SERIF, va="top")

    def line(self, x1, y1, x2, y2, color, width=1.0, alpha=1.0):
        self.fig.add_artist(
            Line2D(
                [x1, x2],
                [y1, y2],
                transform=self.fig.transFigure,
                lw=width,
                color=color,
                alpha=alpha,
            )
        )

    def key(self, x, y, value, color, size=15):
        self.line(x, y, x + 0.021, y, color, 3.5)
        self.text(x + 0.031, y, value, size)

    def box(self, rect):
        ax = self.fig.add_axes(rect, facecolor="none")
        ax.set_axis_off()
        return ax

    def plot(self, rect, xtitle="", ytitle="", *, nx=5, ny=4):
        ax = self.fig.add_axes(rect, facecolor="none")
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(colors=self.mute, length=0, pad=7, labelsize=13)
        ax.grid(axis="y", color=self.mute, alpha=0.24, lw=0.8)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nx))
        ax.yaxis.set_major_locator(MaxNLocator(ny))
        ax.set_xlabel(xtitle, color=self.mute, labelpad=8, fontsize=15)
        ax.set_ylabel(ytitle, color=self.mute, labelpad=8, fontsize=15)
        return ax

    def atoms(self, rect, xyz, width, colors, radii):
        """Draw a three-dimensional view with a constant length scale."""
        size = round(min(rect[2] * 16, rect[3] * 9) * self.fig.dpi)
        image = render_spheres(
            xyz,
            colors=colors,
            radii=radii,
            size=size,
            width=width,
            samples=2 if self.fig.dpi >= 120 else 1,
        )
        self.box(rect).imshow(image, interpolation="none")

    def molecular_frame(self, rect, frame, width, angles, highlights=()):
        """Carbon and hydrogen sites with optional markers on reacting atoms."""
        xyz = rotate(frame.positions, *angles)
        radii = [0.46 if z == 1 else 0.79 for z in frame.numbers]
        colors = [
            self.b if i in highlights else "#f5eede" if z == 1 else "#38aaa4"
            for i, z in enumerate(frame.numbers)
        ]
        self.atoms(rect, xyz, width, colors, radii)

    def draw(self):
        canvas = self.fig.canvas
        canvas.draw()
        renderer = canvas.get_renderer()
        width, height = canvas.get_width_height()
        for text in self.fig.texts:
            bbox = text.get_window_extent(renderer)
            if bbox.xmin < 0 or bbox.xmax > width or bbox.ymin < 0 or bbox.ymax > height:
                raise ValueError(f"Text extends off the page: {text.get_text()}")
        return np.asarray(canvas.buffer_rgba())
