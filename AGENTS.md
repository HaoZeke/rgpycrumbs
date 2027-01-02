# Contributor guide

Working notes for changing or scripting against `rgpycrumbs`. The manual is Org under `docs/orgmode/` (`docs/source/llms.txt` maps it; `llms-full.txt` bundles it). Task guides live under `skills/`. Detailed layout and pitfalls live in `docs/maintainer/agent-reference.md`.

## What rgpycrumbs is

- Command dispatcher: `rgpycrumbs GROUP TOOL ARGS` executes `rgpycrumbs/GROUP/TOOL.py` (`-` -> `_`), by default via `uv run --script` using each script's PEP 723 header. Groups: `chemgp`, `eon`, `func`, `geom`, `orca`, `parsers`, `plumed`, `prefix`, `qmcpack`, `run`, `surfaces`, `surrogate`, `uma`. `rgpycrumbs config show` prints merged config.
- Library: public surface in `rgpycrumbs.api` (`docs/orgmode/explanation/public_api.org`). `import rgpycrumbs` needs only `click`, `numpy`, `rich`; `.surfaces`, `.interpolation`, and `.geom` lazy-load `jax`, `scipy`, `ase`.

## Install

```bash
uv sync --extra test          # Python >= 3.10; CI uses --all-extras
uv run rgpycrumbs --help
```

Dispatched tools require Python >= 3.11 and `uv`. Suites needing conda packages (`ira`, `tblite`, `ovito`, `eOn`) use `pixi` (`linux-64` environments: `test`, `surfaces`, `fragments`, `eonmlflow`, `ptm`, `docs`, `bench`).

## Test

CI (`.github/workflows/ci_test.yml`, `ci_doctest.yml`, `ci_tutorials.yml`, `ci_skills.yml`) runs:

```bash
uv run --extra test pytest -m pure
uv run --extra test pytest --pep723-check -m pep723 \
  --override-ini="python_files=" --ignore=rgpycrumbs/chemgp rgpycrumbs/
uv run --extra test --with "scipy>=1.11" pytest -m interpolation
uv run --extra test --with "ase>=3.22" --with "scipy>=1.11" pytest -m align
pixi r -e fragments pytest -m fragments
pixi r -e surfaces pytest -m surfaces
uv run --extra test python3 scripts/run_org_doctests.py docs/orgmode/tutorials/*.org
python scripts/skills/run_skills.py --no-run
uv run python scripts/skills/run_skills.py --only rgpycrumbs-cli --only rgpycrumbs-add-tool
```

Also run the `build_llms.py --check` and generator unittest steps from `.github/workflows/ci_skills.yml`.

Declared markers (`pyproject.toml`): `pure`, `interpolation`, `align`, `surfaces`, `fragments`, `eon`, `ptm`, `ira`, `slow`. Pass `-rs` to see environment-gated skips. Any unpinned import in a tool fails `--pep723-check`.

## Lint and docs

```bash
uvx prek run -a    # ruff (line length 90, py310), ruff-format, taplo, codespell, YAML/TOML
pixi r docbld      # genfigs, Org -> RST export, sphinx-build docs/source docs/build
```

`docs/source/*.rst` is generated and gitignored; edit `docs/orgmode/`.

## Common tasks

- CLI usage, dependency inspection, pins: `skills/rgpycrumbs-cli/`.
- eOn NEB plots/barriers: `skills/rgpycrumbs-neb-plots/`.
- Add a tool: `skills/rgpycrumbs-add-tool/`.
- Manual edits: edit `.org`, add new pages to a toctree (`#+BEGIN_EXPORT rst`) and `docs/source/llms.txt`, then refresh `llms-full.txt` with `build_llms.py` (see `.github/workflows/ci_skills.yml`).
- README edits: edit `readme_src.org`, run `bash scripts/org_to_md.sh readme_src.org README.md` with Emacs 30.2 (Org 9.7.11; Emacs 29 adds extra blank lines).
- Newsfragment: `docs/newsfragments/NAME.TYPE.rst` (`+` prefix without issue number; `TYPE` in `security`, `removed`, `deprecated`, `added`, `dev`, `changed`, `fixed`, `misc`), staged with `git add -f` (`.gitignore` ignores `*.rst`). Never hand-edit `CHANGELOG.rst`.
- Commits: Conventional Commits (`type(scope): subject`) using cocogitto default types (`docs`, not `doc`). Releases: `docs/orgmode/contributing/release.org`.

See `docs/maintainer/agent-reference.md` for full repository layout and runtime/dispatcher pitfalls.
