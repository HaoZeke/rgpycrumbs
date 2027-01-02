# rgpycrumbs agent reference

Extended layout and runtime/dispatcher pitfalls complementing the root contributor guide.

## Repository layout

- `rgpycrumbs/cli.py`: command dispatcher, discovery, pins, and `uv run`.
- `rgpycrumbs/config.py`: layered `rgpkgs.toml` config.
- `rgpycrumbs/locks.py`: lockfile and SBOM readers.
- `rgpycrumbs/_aux.py`: `ensure_import` runtime installer into `~/.cache/rgpycrumbs/deps`.
- `rgpycrumbs/GROUP/`: command group directories (tools and library modules).
- `tests/`: marker-split pytest suite.
- `docs/orgmode/`, `docs/source/`, `docs/orgmode/tutorials/data/`, `docs/newsfragments/`: Org manual, Sphinx setup, sample eOn runs, towncrier fragments.
- `skills/`: task guides (`SKILL.md` and `scripts/`).
- `scripts/`: Org doctest runner, README export, `llms-full.txt` generator (`build_llms.py`), and `skills/`.
- `readme_src.org`: source of `README.md`.

## Pitfalls

- Version comes from git tags via hatch-vcs into `rgpycrumbs/_version.py` (an unbuilt tree reports `unknown`). Never set a version in `pixi.toml` (`scripts/check_version.py` rejects it).
- `rgpycrumbs GROUP TOOL --help` runs `uv` and installs the tool's full PEP 723 dependencies first; read options under `https://rgpycrumbs.rgoswami.me/tools/` without installing.
- Several tool headers pull `readcon` and `chemparseplot` from git via `[tool.uv.sources]`, requiring Rust >= 1.85 (`edition2024`). Installing PyPI releases into the active environment avoids building (`skills/rgpycrumbs-neb-plots/`).
- When `uv` is missing, or when `readcon`, `matplotlib`, `polars`, `ase`, and `chemparseplot` all import in the current Python, the dispatcher runs directly with the active Python instead of `uv`. `RGPKGS_FORCE_UV=1` forces `uv`; `RGPYCRUMBS_DEV=1` enables `--dev` (`RGPKGS_DEV=1` does not).
- Sixteen listed commands (such as `geom analysis` and `func muller-brown`) are library modules that raise `ModuleNotFoundError` under `uv` or exit 0 silently (`skills/rgpycrumbs-cli/SKILL.md` lists them).
- `eon plt-neb` and other periodic-alignment tools install `readcon-ops` (which builds `minimage` in Rust from git) into `~/.cache/rgpycrumbs/deps` on first run, needing network and `cargo`. Each alignment thread invokes the installer; a failed install drops the step with `Failed to process step` while exiting 0.
- `rgpycrumbs eon plt-neb --plot-type landscape` caches to `.neb_landscape.parquet` in the current directory and reuses it across bands; pass `--cache-file` or `--force-recompute`.
- Tool scripts declare `requires-python = ">=3.11"` while the package supports 3.10, so `--dev` on Python 3.10 can fail.
- `uv.lock` is gitignored; `pixi.lock` is committed.
- `llms-full.txt` is generated; never edit by hand. CI fails when it is stale or when `docs/source/llms.txt` links a missing page.
