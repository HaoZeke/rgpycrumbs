#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "ase>=3.23,<4",
#   "chemparseplot[plot,neb]>=1.19.0,<2",
#   "matplotlib>=3.10,<3.11",
#   "numpy>=2,<3",
#   "pydseamslib>=2.16,<3",
#   "rgpycrumbs>=1.18.1,<2",
#   "scipy>=1.13,<2",
# ]
# ///
"""Render individual plates and an optional 80 second film about molecular landscapes."""

import argparse
import gc
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from clusters import cage, committor, packing
from fields import diffusion, hills, potential
from layout import SERIF, Page
from observations import Inputs
from paths import hydrogen, reaction, saddle, solvers
from score import FPS, FRAMES_PER_BEAT, score

SCENES = (
    cage,
    packing,
    committor,
    hydrogen,
    reaction,
    saddle,
    solvers,
    diffusion,
    hills,
    potential,
)
POSTERS = (0.32, 0.56, 1, 0.733, 0.555, 1, 0.525, 1, 1, 1)
DPI = 120
FFMPEG = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]


def _credits(_data, _t, dpi, progress):
    """Credit sources of the adapted teaching data on screen as well as in print."""
    page = Page(10, "Molecular landscapes", "rgoswami.me", dpi, progress=progress)
    page.text(0.5, 0.666, "Molecular landscapes", 57, family=SERIF, ha="center")
    page.text(
        0.5,
        0.505,
        "landfold    /    chemparseplot    /    rgpycrumbs",
        23,
        page.a,
        ha="center",
    )
    page.text(0.5, 0.313, "LJ38 data adapted from Michele Ceriotti", 16, ha="center")
    page.text(
        0.5,
        0.252,
        "Statistical methods in atomistic computer simulations, exercise 5 (2019)",
        15,
        page.mute,
        ha="center",
    )
    page.text(
        0.5,
        0.121,
        "CC BY-SA 4.0     ·     huggingface.co/datasets/HaoZeke/plot-docs",
        15,
        page.mute,
        ha="center",
    )
    return page


def render_clip(scene, data, dest, number):
    """Send uncompressed frames directly to the video encoder."""
    count = (8 if scene is _credits else 12) * FRAMES_PER_BEAT
    command = [
        *FFMPEG,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        "1920x1080",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "medium",
        "-crf",
        "16",
        "-g",
        str(FPS * 2),
        str(dest),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:  # noqa: S603
        for index in range(count):
            position = index / (count - 1)
            progress = None if scene is _credits else (number + position) / len(SCENES)
            page = scene(data, position, DPI, progress)
            encoder.stdin.write(page.draw().data)
            page.fig.clear()
            if index % 20 == 19:
                gc.collect()
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)


def render(job):
    """Render a scene at print resolution and optionally encode its motion."""
    number, args, folder = job
    scene = (*SCENES, _credits)[number]
    print(f"Rendering {scene.__name__}", flush=True)
    data = Inputs(args.landfold, args.chemparseplot, args.pentamer)
    if scene is not _credits:
        target = args.output / scene.__name__
        page = scene(data, POSTERS[number], DPI, None)
        page.draw()
        for suffix in ("png", "pdf", "svg"):
            page.fig.savefig(target.with_suffix("." + suffix))
        # Keep the print palette and the original preview for existing links.
        page.fig.savefig(target.with_name(target.name + "-web.png"), dpi=75)
        alternate = not page.light
        page.fig.clear()
        page = scene(data, POSTERS[number], DPI, None, light=alternate)
        page.draw()
        suffix = "light" if alternate else "dark"
        page.fig.savefig(target.with_name(f"{target.name}-web-{suffix}.png"), dpi=75)
        page.fig.clear()
    if args.film:
        render_clip(scene, data, folder / f"{number:02d}.mp4", number)


def assemble(folder, output):
    """Join scenes on exact beat boundaries without an extra video encode."""
    parts = "".join(f"file '{i:02d}.mp4'\n" for i in range(len(SCENES) + 1))
    (folder / "clips.txt").write_text(parts, encoding="utf-8")
    score(folder / "score.wav")
    subprocess.run(  # noqa: S603
        [
            *FFMPEG,
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            "clips.txt",
            "-i",
            "score.wav",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "224k",
            "-metadata",
            "title=Molecular landscapes",
            "-metadata",
            "copyright=CC BY-SA 4.0",
            "-movflags",
            "+faststart",
            str(output.resolve() / "molecular-landscapes.mp4"),
        ],
        cwd=folder,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--landfold", type=Path, default=Path("landfold"), help="Landfold checkout"
    )
    parser.add_argument(
        "--chemparseplot",
        type=Path,
        default=Path("chemparseplot"),
        help="Chemparseplot checkout containing the ORCA output",
    )
    parser.add_argument(
        "--pentamer", type=Path, default=Path("pentamer"), help="lj-band output"
    )
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--scene", action="append", choices=[s.__name__ for s in SCENES])
    parser.add_argument(
        "--film", action="store_true", help="Also encode the film and score"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.film and args.scene:
        parser.error("Use --film without --scene to include all ten plates")
    if args.film and not shutil.which("ffmpeg"):
        parser.error("The film needs ffmpeg with libx264 and AAC")
    args.output.mkdir(parents=True, exist_ok=True)
    selected = [
        i
        for i, scene in enumerate(SCENES)
        if not args.scene or scene.__name__ in args.scene
    ]
    if args.film:
        selected.append(len(SCENES))
    with TemporaryDirectory(prefix="atlas-") as tmp:
        folder = Path(tmp)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(render, [(n, args, folder) for n in selected]))
        if args.film:
            assemble(folder, args.output)


if __name__ == "__main__":
    main()
