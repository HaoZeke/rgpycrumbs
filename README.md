# rgpycrumbs

Where does the bicyclobutane ring open? Follow twenty images across
a two-dimensional energy map. The diamond marks the highest image.
The star is an independent reference structure.

[![Image 8 and the mlFSM reference lie at the bend in the bicyclobutane path. The strip shows both structures alongside the reactant and product.](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/c455351b1a0e42cc9cf0674a5226416b7066dbf7/methods/bicyclobutane-web.png)](https://rgpycrumbs.rgoswami.me/bicyclobutane.html)

[Turn the molecule](https://rgpycrumbs.rgoswami.me/bicyclobutane.html) · [Print the plate](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/c455351b1a0e42cc9cf0674a5226416b7066dbf7/methods/bicyclobutane.pdf) · [Run a calculation with uv](https://rgpycrumbs.rgoswami.me/tutorials/neb-corpus.html) · [Reproduce three MethodsX paths](https://rgpycrumbs.rgoswami.me/tutorials/neb-examples.html)

Follow two forming bonds along a Diels–Alder reaction. The four curves come
from successive elastic bands. Each dot on the last curve has a corresponding
molecular structure.

[![Four bands over the reaction coordinate and two carbon–carbon distances in a cycloaddition](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/reaction-web.png)](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/reaction.pdf)

[Reproduce the barrier](https://rgpycrumbs.rgoswami.me/tutorials/first-project.html) · [Watch the film (80 s)](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/molecular-landscapes.mp4) · [Odysee](https://odysee.com/@rgvids/molecular-landscapes) · [Browse ten worked examples](https://rgpycrumbs.rgoswami.me/tutorials/molecular-atlas.html)

`rgpycrumbs` fits surfaces, matches structures and plots atomistic simulations.
Use its Python modules in a notebook or run a command with [uv](https://docs.astral.sh/uv/).
To reproduce the carbon cage and the Müller–Brown potential, run the
following from the [repository](https://github.com/HaoZeke/rgpycrumbs) root.

```
uv run --script examples/plot_atlas/render.py --scene cage --scene potential
```

Look in `output/` for a small preview, a full resolution PNG, a PDF and
an SVG of each figure. The [rendering instructions](https://github.com/HaoZeke/rgpycrumbs/tree/main/examples/plot_atlas) also cover the score
and the calculations behind the other eight examples.


# Table of Contents

- [About](#about)
  - [Ecosystem Overview](#ecosys)
  - [CLI Design Philosophy](#cli-how)
  - [Documentation](#docs)
- [Usage](#usage)
  - [Library API](#library-api)
  - [CLI Tools](#cli-tools)
- [Contributing](#contributing)
  - [Development](#development)
  - [Release Process](#release-notes)
- [License](#license)


<a id="about"></a>

# About

![img](https://raw.githubusercontent.com/HaoZeke/rgpycrumbs/refs/heads/main/branding/logo/pycrumbs_logo.webp)

[![Tests](https://github.com/HaoZeke/rgpycrumbs/actions/workflows/ci_test.yml/badge.svg)](https://github.com/HaoZeke/rgpycrumbs/actions/workflows/ci_test.yml) [![Linting](https://github.com/HaoZeke/rgpycrumbs/actions/workflows/ci_prek.yml/badge.svg)](https://github.com/HaoZeke/rgpycrumbs/actions/workflows/ci_prek.yml) [![Docs](https://github.com/HaoZeke/rgpycrumbs/actions/workflows/ci_docs.yml/badge.svg)](https://github.com/HaoZeke/rgpycrumbs/actions/workflows/ci_docs.yml) [![PyPI](https://img.shields.io/pypi/v/rgpycrumbs)](https://pypi.org/project/rgpycrumbs/) [![Python](https://img.shields.io/pypi/pyversions/rgpycrumbs)](https://pypi.org/project/rgpycrumbs/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![One Good Tutorial docs checklist v1: adopted](https://onegoodtutorial.org/badge/adopted-v1.svg)](https://onegoodtutorial.org/about/badge/?v=1) [![Benchmarks](https://img.shields.io/badge/benchmarks-asv--perch-orange)](https://github.com/HaoZeke/asv-perch) [![Hatch project](https://img.shields.io/badge/build-Hatch-blue.svg)](https://github.com/pypa/hatch) [![DOI](https://zenodo.org/badge/795596895.svg)](https://doi.org/10.5281/zenodo.18529798)

A **pure-python** computational library and CLI toolkit for chemical physics research.
`rgpycrumbs` provides both importable library modules for computational tasks (surface fitting, structure analysis, interpolation) and a dispatcher-based CLI for running self-contained research scripts.

Heavy optional dependencies (JAX, SciPy, ASE) are resolved lazily at first use.
A bare `pip install rgpycrumbs` gives the full API surface.
The actual backend libraries load on demand from the current environment, a shared cache, or (with `RGPYCRUMBS_AUTO_DEPS=1`) via automatic `uv` installation.
CUDA-aware resolution avoids pulling GPU libraries on CPU-only machines.

The library side offers:

- Surface fitting in `rgpycrumbs.surfaces`, with JAX-based kernel methods and gradient-enhanced variants for interpolating energy surfaces.
  Its kernels are thin plate splines (TPS), radial basis functions (RBF), Matérn, squared exponential and inverse multiquadric (IMQ).
- Structure analysis in `rgpycrumbs.geom.analysis`, with distance matrices, bond matrices and fragment detection through ASE.
- Structure matching in `rgpycrumbs.geom.ira` by iterative rotations and assignments (IRA), for comparing structures by RMSD.
- Spline interpolation utilities in `rgpycrumbs.interpolation`.
- Shared data structures for NEB paths, saddle searches and molecular geometries in `rgpycrumbs.basetypes`.

The CLI tools rely on optional dependencies fetched on-demand via PEP 723 + `uv`.


<a id="ecosys"></a>

## Ecosystem Overview

`rgpycrumbs` is the central hub of an interlinked suite of libraries.

![img](https://raw.githubusercontent.com/HaoZeke/rgpycrumbs/main/branding/logo/ecosystem.png)


<a id="cli-how"></a>

## CLI Design Philosophy

The dispatcher finds the script in the selected command group. It calls
`uv` with the script's [PEP 723](https://peps.python.org/pep-0723/) dependencies in an isolated environment.
The base package requires Click, NumPy and Rich. For library use, install
the optional dependencies in your environment or opt into on-demand
resolution with `RGPYCRUMBS_AUTO_DEPS=1`.


<a id="docs"></a>

## Documentation

The manual is at <https://rgpycrumbs.rgoswami.me/>, built from the Org files under [docs/orgmode/](https://github.com/HaoZeke/rgpycrumbs/tree/main/docs/orgmode).
Its map, [llms.txt](https://rgpycrumbs.rgoswami.me/llms.txt), lists the pages with a line on what each covers, and [llms-full.txt](https://github.com/HaoZeke/rgpycrumbs/blob/main/llms-full.txt) has every page but the API reference in one Markdown file, generated by `scripts/llms/build_llms.py`.
[skills/](https://github.com/HaoZeke/rgpycrumbs/tree/main/skills) has task guides with scripts that CI runs: running a tool and pinning what it installs, barriers and figures from an eOn NEB run, and adding a tool.


<a id="usage"></a>

# Usage


<a id="library-api"></a>

## Library API

The library modules can be imported directly.
Dependencies resolve automatically when `RGPYCRUMBS_AUTO_DEPS=1` is set (requires `uv` on PATH), or install extras explicitly:

```
# Surface fitting (requires jax: pip install jax  # or AUTO_DEPS)
from rgpycrumbs.surfaces import get_surface_model
model = get_surface_model("tps")

# Structure analysis (requires ase, scipy: export RGPYCRUMBS_AUTO_DEPS=1)
from rgpycrumbs.geom.analysis import analyze_structure

# Spline interpolation (requires scipy: pip install scipy  # or AUTO_DEPS)
from rgpycrumbs.interpolation import spline_interp

# Data types (no extra deps)
from rgpycrumbs.basetypes import nebpath, SaddleMeasure
```


<a id="cli-tools"></a>

## CLI Tools

To list the command groups and inspect the options for a tool, run

```
uvx rgpycrumbs --help
uvx rgpycrumbs eon plt-neb --help
```

The [command index](https://rgpycrumbs.rgoswami.me/tutorials/cli-command-atlas.html) covers all eleven groups. Each tool declares its own
dependencies. For instance, `landfold plot-grid` reads a native histogram.
It needs no surface fit.

[![LJ38 histogram with two marginal distributions and white unoccupied cells](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/rgpycrumbs/gallery/grid.png)](https://rgpycrumbs.rgoswami.me/tools/landfold/index.html)


### eOn

- Plotting NEB Paths (`plt-neb`), stitch (`plt-neb-stitch`), dimers (`gen-dimer`), KMC (`plt-kmc`)

  Library (no CLI argv): `from rgpycrumbs.eon import plot_neb` then `plot_neb(plot_type="profile", con_file="neb.con", output_file="1D.png")`.
  
  `plt-neb` can show energies in another unit and draw its structure strips with xyzrender.
  `plt-neb-stitch` builds a continuous band from multi-segment minimizations (v1.8+).
  `gen-dimer` seeds saddle searches from NEB peaks.
  `plt-kmc` plots kinetic Monte Carlo (KMC) timelines.
  `plt-min` takes `--energy-cap` or `--energy-cap-window` to clip high energies before the surface fit and the color scale.
  
  eOn **job-config** authorship (`write_eon_config`, `seed_dimers`, MLflow hydrate) needs `eon-schema>=0.2` (`pip install 'rgpycrumbs[eon]'`).
  Plotting still goes through `chemparseplot`.
  The `config.ini` tooling does **not** need eon-akmc.

- Plotting NEB Paths (`plt-neb`) detail

  This script plots the energy surface of Nudged Elastic Band (NEB) calculations in 2D, with optional structure rendering.
  
  The default `grad_imq` method uses gradient-enhanced Inverse Multiquadric interpolation on 2D root-mean-square deviation (RMSD) projections [1].
  The approach projects high-dimensional structures onto 2D coordinates (reactant distance `r` vs product distance `p`) and fits a smooth surface using energy values and their gradients.
  
  [1] R. Goswami, "Two-dimensional RMSD projections for reaction path visualization and validation," *MethodsX*, p. 103851, Mar. 2026, doi: [10.1016/j.mex.2026.103851](https://doi.org/10.1016/j.mex.2026.103851).
  
  Use the [pentamer example](https://rgpycrumbs.rgoswami.me/tools/chemgp/index.html) to make `pentamer/gp/band.h5`. This command
  places the reactant, the highest image and the product below the
  energy profile.
  
  ```
  uvx rgpycrumbs eon plt-neb --source hdf5 --input-h5 pentamer/gp/band.h5 \
    --plot-structures crit_points --strip-renderer spheres \
    --perspective-tilt 15 --normalize-rc --dpi 160 -o neb.png
  ```
  
  ![A nine-image elastic band with three snapshots of the five-site cluster](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/rgpycrumbs/gallery/neb.png)
  
  For a two-dimensional view, the [NEB tutorial](https://rgpycrumbs.rgoswami.me/tutorials/neb-visualization.html) compares the interpolants,
  the extent of the measurements and the evolution of the band. With
  `--surface-type idw`, the estimated energy lies between the measured
  extremes. Gaussian process maps show the full extrapolation with
  contours of relative variance.

- Splitting `.con` files (`con-splitter`)

  This script takes a multi-image trajectory file (e.g., from a finished NEB calculation) and splits it into individual frame files, creating an input file for a new calculation.
  
  To split a trajectory file:
  
  ```
  rgpycrumbs eon con-splitter neb_final_path.con --images-per-path 7 --output-dir initial_images
  ```
  
  This will create a directory named `initial_images` containing `ipath_000.con`, `ipath_001.con`, etc., along with an `ipath.dat` file listing their paths.


<a id="contributing"></a>

# Contributing

All contributions are welcome, but for the CLI tools please follow [the advice on Python script structure at realpython.com](https://realpython.com/python-script-structure/).


<a id="development"></a>

## Development

This project uses [`uv`](https://docs.astral.sh/uv/) as the primary development tool with [`hatchling`](https://hatch.pypa.io/) + [`hatch-vcs`](https://github.com/ofek/hatch-vcs) for building and versioning.

```
# Clone and install in development mode with test dependencies
uv sync --extra test

# Run the pure tests (no heavy optional deps)
uv run pytest -m pure

# Run interpolation tests (needs scipy)
uv run --extra interpolation pytest -m interpolation
```


### Branch Structure

Development happens on the `main` branch.
The `readme` branch is an auto-generated orphan containing only the rendered `README.md` and branding assets.
It is the GitHub default branch.


### When is pixi needed?

[Pixi](https://prefix.dev/) is mainly needed for pixi-only or heavy optional packages that we do not auto-install by default:

- The `fragments` tests need `tblite`, `ira_mod`, and `pyvista`.
- Some heavy visualization workflows may still be easier to manage in pixi.

For everything else, `uv` is sufficient.


### Versioning

Versions are derived automatically from **git tags** via `hatch-vcs` (setuptools-scm).
There is no manual version field.
The version is the latest tag, so tag `v1.0.0` gives version `1.0.0`.
Between tags, dev versions are generated automatically (e.g. `1.0.1.dev3+gabcdef`).


<a id="release-notes"></a>

## Release Process

```
# 1. Run the same checks the tag-triggered release workflow expects
uv sync --extra test --extra release
uv run --extra test pytest -m pure
uv run --extra test pytest --pep723-check -m pep723 --override-ini="python_files=" --ignore=rgpycrumbs/chemgp rgpycrumbs/
uvx prek run -a -vvv
pixi run -e docs docbld

# 2. Preview the next semantic version from Conventional Commits
#    cog is not on PyPI; cargo builds it from the cocogitto crate,
#    which needs a Rust toolchain with edition 2024 support
cargo install --locked cocogitto@7.0.0
V=$(cog bump --dry-run --auto)
V=${V#v}
: "${V:?cog bump --dry-run --auto printed no version}"

# 3. Build the release notes from towncrier fragments
#    towncrier headings use X.Y.Z, while the git tag stays vX.Y.Z
uvx towncrier build --version "${V:?}"

# 4. Commit the release notes (historically: release: vX.Y.Z)
git add CHANGELOG.rst docs/newsfragments
git commit -m "release: v${V:?}"
python3 scripts/check_version.py

# 5. Tag the release commit (hatch-vcs derives the package version from tags)
cog bump --auto

# 6. Push main and tags; GitHub Actions handles build/publish/release
git push origin main --tags
```

The existing `.github/workflows/release.yml` publishes to PyPI and creates the GitHub release when a `v*` tag is pushed.


<a id="license"></a>

# License

`rgpycrumbs` is under the Massachusetts Institute of Technology (MIT) License.
This is an academic resource, so **please cite** it as much as possible via:

- The [Zenodo digital object identifier (DOI)](https://doi.org/10.5281/zenodo.18529798) for general use.
- The `wailord` paper for work with the quantum chemistry program (ORCA).
