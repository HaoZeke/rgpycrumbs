# Molecular landscapes

[Watch on Odysee](https://odysee.com/@rgvids/molecular-landscapes) · [Download the film](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/molecular-landscapes.mp4?download=true) · [Browse the plates](https://huggingface.co/datasets/HaoZeke/plot-docs/tree/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas)

[![Twelve pentagons and twenty hexagons close a cage of sixty atoms](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/cage-web.png)](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/cage.pdf)

## Draw a plate

Run the commands from the root of the rgpycrumbs checkout. With
[uv](https://docs.astral.sh/uv/) installed, the first two figures below
need no input files. The cage comes from ASE. The second figure follows
the downhill paths from both saddles on the Müller–Brown potential.

```sh
uv run --script examples/plot_atlas/render.py --scene cage --scene potential
```

Open `output/cage.pdf` or `output/potential.pdf`. Each scene also produces
an SVG, a PNG for print and two smaller PNGs for the web. Choose
`cage-web.png` for a dark page and `cage-web-light.png` for a light page.
For a plate that opens on a light background, such as the hydrogen scan,
the second file ends in `-web-dark.png`. The camera, selected frame
and measurements stay fixed across the pair.

Install Atkinson Hyperlegible for the lettering in the published plates.
The fallback is DejaVu Sans. Use the PDF to share a copy with embedded fonts.

| Start (s) | `--scene` | Input or calculation |
| ---: | --- | --- |
| 0 | cage | ASE C60 and primitive rings from d-SEAMS |
| 7.5 | packing | Two LJ38 minima drawn on the same scale |
| 15 | committor | Landfold projection of 3,451 structures, coloured by their measured committors |
| 22.5 | hydrogen | ORCA H₂ scan from chemparseplot, 33 bond lengths in ångströms |
| 30 | reaction | Four iterations of the Diels–Alder band in the tutorial data |
| 37.5 | saddle | The ethane dimer search in the tutorial data |
| 45 | solvers | Two independently checked paths for a five-site cluster |
| 52.5 | diffusion | The 32-step QMCPACK fixture in `tests/fixtures/qmcpack/` |
| 60 | hills | 96 synthetic periodic hills, shown on a square and a torus |
| 67.5 | potential | Stationary points and descent paths on the Müller–Brown surface |

## Prepare the other inputs

For the LJ38 and hydrogen figures, point the renderer at checkouts of
[Landfold](https://github.com/lode-org/landfold/tree/6ccf50570afa878b8b26ac228cc4b5f4129de498)
and [chemparseplot](https://github.com/HaoZeke/chemparseplot/tree/29b24cbb09327387be02b1d7dbf812995cbdf90a).
The commands assume that the three directories are siblings.
The ORCA scan is included. Landfold's example projects the rows of
`ts.all` in order and writes `out/ts.proj` next to `out/ts.cv`.

```sh
(
  cd ../landfold
  cargo build --release --locked --bin landfold
  bash examples/cosmo-lj38/run.sh
)
```

For the solver comparison, fetch the two endpoints from the
[GPRidge pentamer example](https://github.com/TheochemUI/gpridge/tree/379d3c219df951642d1b10da368e99f16028e10f/examples/lj-pentamer).
Give `lj_band.py` a new directory for the two bands and `summary.json`.

```sh
base=https://raw.githubusercontent.com/TheochemUI/gpridge/379d3c219df951642d1b10da368e99f16028e10f/examples/lj-pentamer
mkdir -p inputs
curl -fsSL "$base/reactant.con" -o inputs/reactant.con
curl -fsSL "$base/product.con" -o inputs/product.con
sha256sum --check <<'END'
6c9245afa828f9d195ba5a4be4ecc25b8d64702ee0e1e9221c10c7d35c0f1f37  inputs/reactant.con
bb478ac2a5df06c56aa224774b1985986163fc8f96fa065255f0f25836dea178  inputs/product.con
END
uv run --script rgpycrumbs/chemgp/lj_band.py \
    inputs/reactant.con inputs/product.con --output pentamer
```

The example used 93 and 13 force calls in the two optimisation runs.
Each path costs another nine calls to check all the images against
the same potential. The reported barriers use those checks.

## Make the film

Omit `--scene` to draw all ten plates. Add `--film` to encode the
80-second film with FFmpeg (libx264 and AAC). Each worker draws a
separate scene. Leave off `--jobs` to run one worker.

```sh
uv run --script examples/plot_atlas/render.py \
    --landfold ../landfold --chemparseplot ../chemparseplot \
    --pentamer pentamer --output output --jobs 4 --film
```

The result is `output/molecular-landscapes.mp4` at 1920 × 1080 and 24
frames per second. [score.py](score.py) synthesises the stereo soundtrack
at 96 beats per minute. Each example takes three bars. The beat sets the
pace of the drawings and has no physical significance. The
[English captions](../../docs/source/_static/molecular-landscapes.en.vtt)
and [chapter track](../../docs/source/_static/molecular-landscapes.chapters.vtt)
are separate WebVTT files.

The LJ38 data are adapted from Michele Ceriotti,
[exercise 5, Statistical methods in atomistic computer simulations](https://github.com/lab-cosmo/sampling-tutorial/tree/bf9b1018215102021847ffb374706defbbe0c16e/ex5)
(2019). The film and plates are available under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
