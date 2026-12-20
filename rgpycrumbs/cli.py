import ast
import contextlib
import errno
import importlib.util
import logging
import os
import re
import shutil
import site
import subprocess
import sys
from pathlib import Path

import click

# Configure logging to output to stderr
logging.basicConfig(level=logging.INFO, format="%(message)s")

# The directory where cli.py is located
PACKAGE_ROOT = Path(__file__).parent.resolve()

# The PEP 723 reference expression, so discovery agrees with what uv reads.
_PEP_723_BLOCK = re.compile(
    r"(?m)^# /// (?P<type>[a-zA-Z0-9-]+)$\s(?P<content>(^#(| .*)$\s)+)^# ///$"
)

# Modules that signal a usable in-env eOn/plot stack (readcon-native CON I/O).
_IN_ENV_STACK_MODULES = ("readcon", "matplotlib", "polars", "ase", "chemparseplot")


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _in_env_stack_ready() -> bool:
    """True when the active interpreter already has the eOn plot/readcon stack.

    Prefer this over ``uv run`` isolation: a host ``uv`` cache can pull a different
    Python (e.g. 3.12) while site-packages still hold 3.13 extension modules
    (numpy), which breaks plotting of readcon-core CON outputs from eOn 2.16+.
    """
    for mod in _IN_ENV_STACK_MODULES:
        try:
            importlib.import_module(mod)
        except ImportError:
            return False
    return True


def _prefer_in_env_interpreter(
    is_dev: bool,
    *,
    force_uv: bool | None = None,
) -> bool:
    """Decide whether to run scripts with ``sys.executable`` instead of ``uv run``."""
    if is_dev or _env_flag("RGPYCRUMBS_DEV") or _env_flag("RGPKGS_DEV"):
        return True
    # force_uv: CLI/env/config layer (None → re-read env only for back-compat)
    if force_uv is True or (force_uv is None and _env_flag("RGPYCRUMBS_FORCE_UV")):
        return False
    if force_uv is False:
        # config explicitly disabled force_uv; still allow stack-ready in-env
        pass
    if shutil.which("uv") is None:
        return True
    # Active env already has readcon + plot deps: use it for CON metadata fidelity.
    return _in_env_stack_ready()


def _normalize_dist_name(name: str) -> str:
    """PEP 503-ish normalize for comparing package names."""
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def _pyproject_project_name(pyproject: Path) -> str | None:
    """Return ``[project].name`` from a pyproject.toml, if present."""
    try:
        text = pyproject.read_text(encoding="utf-8")
    except OSError:
        return None
    # Prefer tomllib when available (3.11+); fall back to a tiny scan.
    try:
        import tomllib
    except ImportError:  # pragma: no cover - py310
        tomllib = None  # type: ignore[assignment]
    if tomllib is not None:
        try:
            data = tomllib.loads(text)
        except Exception:
            data = None
        if isinstance(data, dict):
            project = data.get("project")
            if isinstance(project, dict):
                name = project.get("name")
                if isinstance(name, str) and name.strip():
                    return name.strip()
    # Minimal fallback: first bare name = "..." under [project]
    in_project = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_project = stripped == "[project]"
            continue
        if in_project and re.match(r"name\s*=", stripped):
            _, _, rhs = stripped.partition("=")
            name = rhs.split("#", 1)[0].strip().strip("\"'")
            if name:
                return name
    return None


def _find_editable_source(package_name: str) -> Path | None:
    """Return the local project root for an *editable* install of *package_name*.

    Wheel installs under ``site-packages`` must never map to an unrelated
    monorepo ``pyproject.toml`` above the env (e.g. eOn root named
    ``eon-akmc`` when looking up ``chemparseplot``). Only return a path when:

    1. The module lives outside site-/dist-packages (true editable / src layout), and
    2. The nearest ``pyproject.toml`` has ``[project].name`` matching *package_name*.

    eOn tooling only needs ``eon-schema`` + ``pyeonclient``; never imply ``eon-akmc``.
    """
    try:
        spec = importlib.util.find_spec(package_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return None
    if spec is None:
        return None

    want = _normalize_dist_name(package_name)
    candidates: list[Path] = []
    if spec.origin:
        candidates.append(Path(spec.origin).resolve())
    if spec.submodule_search_locations:
        candidates.extend(Path(loc).resolve() for loc in spec.submodule_search_locations)

    for candidate in candidates:
        search_root = candidate if candidate.is_dir() else candidate.parent
        # Regular wheels live under site-packages / dist-packages — not editable.
        if any(part in {"site-packages", "dist-packages"} for part in search_root.parts):
            continue
        for parent in (search_root, *search_root.parents):
            pyproject = parent / "pyproject.toml"
            if not pyproject.is_file():
                continue
            proj_name = _pyproject_project_name(pyproject)
            if proj_name is None:
                return None
            if _normalize_dist_name(proj_name) == want:
                return parent
            # First pyproject is a different project — do not climb further.
            return None
    return None


def _uv_editable_sources() -> list[Path]:
    """Return local editable roots that should satisfy script dependencies.

    Only true editable checkouts of chemparseplot (name-matched). Never the
    eOn monorepo / eon-akmc tree.
    """
    sources: list[Path] = []
    for package_name in ("chemparseplot",):
        source = _find_editable_source(package_name)
        if source is not None:
            sources.append(source)
    return sources


def _declares_script_metadata(path: Path) -> bool:
    """Return whether *path* carries a PEP 723 ``script`` metadata block."""
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    return any(block["type"] == "script" for block in _PEP_723_BLOCK.finditer(source))


def _get_scripts_in_folder(folder_name: str) -> list[str]:
    """Returns a sorted list of CLI script names (without extension) in a folder.

    A public Python file is a command only when it declares a PEP 723
    ``script`` metadata block. Library modules and internal files (``_*``)
    are never registered. A ``cli_`` prefix is dropped from the command name.

    .. versionchanged:: 1.14.0
       Commands need a PEP 723 script block. Library modules without one
       used to be registered as commands that did nothing.
    """
    folder_path = PACKAGE_ROOT / folder_name
    if not folder_path.is_dir():
        return []

    scripts = []
    for f in folder_path.glob("*.py"):
        if f.name.startswith("_") or not _declares_script_metadata(f):
            continue
        stem = f.stem
        # Strip 'cli_' prefix if present for cleaner command names
        if stem.startswith("cli_"):
            stem = stem[4:]
        scripts.append(stem)

    return sorted(set(scripts))


def _script_path(group: str, script_name: str) -> Path:
    """Resolve the same public name as discovery, including ``cli_`` entry points."""
    filename = script_name.replace("-", "_") + ".py"
    folder = PACKAGE_ROOT / group
    prefixed = folder / ("cli_" + filename)
    if prefixed.is_file() and _declares_script_metadata(prefixed):
        return prefixed
    return folder / filename


def _expose_package(env: dict[str, str], root: Path) -> None:
    """Expose the dispatcher without leaking the parent interpreter's packages."""
    directory = root / "imports"
    directory.mkdir()
    target = directory / "rgpycrumbs"
    try:
        target.symlink_to(PACKAGE_ROOT, target_is_directory=True)
    except OSError:
        # Windows accounts can lack permission to create directory symlinks.
        shutil.copytree(
            PACKAGE_ROOT, target, ignore=shutil.ignore_patterns("__pycache__")
        )
    extra = env.get("PYTHONPATH", "").split(os.pathsep)
    env["PYTHONPATH"] = os.pathsep.join([str(directory), *filter(None, extra)])


def _apply_script_pins(script: Path, constraints: list[str]) -> None:
    """Constrain the PEP 723 resolver in the temporary copy of a script.

    Script metadata constrains both direct and transitive dependencies.
    A package outside the resolved dependency tree stays uninstalled.
    """
    import json

    source = script.read_text(encoding="utf-8")
    block = next(
        (m for m in _PEP_723_BLOCK.finditer(source) if m["type"] == "script"), None
    )
    if block is None:
        raise click.ClickException(f"{script.name} lacks PEP 723 script metadata")
    content = block["content"]
    if re.search(r"(?m)^#\s*(?:tool\.uv\.)?constraint-dependencies\s*=", content):
        raise click.ClickException(f"{script.name} defines its own uv constraints")
    from rgpycrumbs.locks import validate_pin

    if any("\r" in line or "\n" in line for line in constraints):
        raise click.ClickException("A package pin must fit on one line")
    for line in constraints:
        name, sep, version = line.partition("==")
        if sep != "==":
            raise click.ClickException("A package pin must be name==version")
        try:
            validate_pin(name, version)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    setting = "# constraint-dependencies = " + json.dumps(constraints) + "\n"
    section = re.search(r"(?m)^#\s*\[tool\.uv\][ \t]*(?:#.*)?\n", content)
    if section is None:
        content += "# [tool.uv]\n" + setting
    else:
        content = content[: section.end()] + setting + content[section.end() :]
    source = source[: block.start("content")] + content + source[block.end("content") :]
    script.write_text(source, encoding="utf-8")


def _load_lock_pins_or_exit(lock_path: str | Path) -> dict[str, str]:
    """Load PyPI pins from uv.lock / pylock / CycloneDX; exit on failure."""
    from rgpycrumbs.locks import detect_lock_format, load_pypi_pins

    path_str = str(lock_path)
    try:
        pins = load_pypi_pins(path_str)
    except FileNotFoundError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    except ValueError as exc:
        click.echo(f"Error: invalid lock/SBOM: {exc}", err=True)
        sys.exit(1)
    except ImportError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)
    fmt = detect_lock_format(path_str)
    click.echo(
        f"--> Lock ({fmt.value}) {path_str}: {len(pins)} PyPI pin(s) for constraints",
        err=True,
    )
    return pins


def _verbose_arguments(script: Path, args: list[str]) -> list[str]:
    """Log the command shape without importing the script or printing user data."""
    if not args:
        return []
    flags = {"-h", "--help"}
    verbs = set()
    # Read literal declarations only. A newer Python grammar or an indirect
    # declaration can leave names unknown, in which case values stay hidden.
    with contextlib.suppress(OSError, UnicodeError, SyntaxError):
        tree = ast.parse(script.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr in {"option", "add_argument"}:
                flags.update(
                    arg.value
                    for arg in node.args
                    if isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and arg.value.startswith("-")
                )
            elif node.func.attr == "command" and node.args:
                name = node.args[0]
                if isinstance(name, ast.Constant) and isinstance(name.value, str):
                    verbs.add(name.value)
    preview = []
    positional = False
    for index, value in enumerate(args):
        key, sep, _ = value.partition("=")
        if value == "--":
            positional = True
        if not positional and key in flags:
            preview.append(key + ("=<redacted>" if sep else ""))
        elif index == 0 and value in verbs:
            preview.append(value)
        else:
            preview.append("<redacted>")
    return preview


def _write_bytes_nofollow(path: Path, data: bytes) -> None:
    """Write ``path`` without following a symlink planted at that name."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    elif path.is_symlink():
        raise OSError(errno.ELOOP, "refusing to follow symlink", str(path))
    fd = os.open(path, flags, 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def _report_references(report: Path, destination: Path | None) -> None:
    """Emit the tool's references once, even if it runs in an isolated uv environment."""
    from rgpycrumbs import _citations

    for package in ("rgpycrumbs", "chemparseplot"):
        note = report / f"{package}.txt"
        try:
            text = note.read_text(encoding="utf-8")
        except FileNotFoundError:
            # A standalone script can use the launcher without importing it.
            if package == "rgpycrumbs":
                _citations.emit_citations(out_dir=destination)
            continue
        click.echo(text, err=True, nl=False)
        if destination is not None:
            filename = f"{package}_citations.bib"
            source = report / filename
            if not source.is_file():
                continue
            target = destination / filename
            try:
                _write_bytes_nofollow(target, source.read_bytes())
            except OSError as exc:
                if exc.errno != errno.ELOOP:
                    raise
                raise click.ClickException(
                    f"refusing to follow symlink {target}"
                ) from exc
            click.echo(f"BibTeX written to {target}", err=True)


def _citation_options(command):
    command = click.option(
        "--no-cite", is_flag=True, help="Suppress citation notes and BibTeX output."
    )(command)
    return click.option(
        "--cite-dir",
        type=click.Path(exists=True, writable=True, file_okay=False, path_type=Path),
        help="Save a BibTeX file per package in this directory.",
    )(command)


def _dispatch(
    group: str,
    script_name: str,
    script_args: tuple,
    is_dev: bool = False,
    is_verbose: bool = False,
    lock_path: str | None = None,
    sbom_path: str | None = None,
    no_cite: bool = False,
    cite_dir: Path | None = None,
):
    """
    Sets up the environment and runs the target script via 'uv run'.

    Preferred entry is this dispatcher (``rgpycrumbs`` / ``python -m
    rgpycrumbs.cli``). Raw ``uv run <script.py>`` is not the primary path.

    Pins/lock resolution (highest wins): CLI ``--lock``/``--sbom`` → env
    ``RGPYCRUMBS_LOCK``/``_SBOM`` → project ``rgpycrumbs.toml`` → user
    ``~/.config/rgpycrumbs/config.toml``. Formats: uv.lock, PEP 751 pylock,
    CycloneDX. TOML ``[pins.packages]`` merge on top of the lock file.
    """
    import json
    import tempfile

    from rgpycrumbs.config import (
        load_config,
        resolve_auto_deps_default,
        resolve_force_uv,
        resolve_lock_path_layered,
    )
    from rgpycrumbs.locks import (
        PINS_ENV,
        SBOM_PINS_ENV,
        checked_pins,
        pins_from_env,
        pins_to_constraint_lines,
    )

    script_path = _script_path(group, script_name)

    if not script_path.is_file():
        click.echo(f"Error: Script not found at '{script_path}'", err=True)
        sys.exit(1)

    try:
        cfg = load_config()
    except (FileNotFoundError, ValueError, ImportError) as exc:
        click.echo(f"Error: config: {exc}", err=True)
        sys.exit(1)

    if is_verbose and cfg.sources:
        click.echo(
            "VERBOSE: config sources -> " + ", ".join(str(p) for p in cfg.sources),
            err=True,
        )

    resolved_lock = resolve_lock_path_layered(
        cli_lock=lock_path,
        cli_sbom=sbom_path,
        config=cfg,
    )
    pins: dict[str, str] = {}
    if resolved_lock is not None:
        pins = _load_lock_pins_or_exit(resolved_lock)
    # [pins.packages] from TOML override lock-file versions.
    # Environment pins are last, matching api.suite_pins.
    for name, ver in cfg.merged_package_pins_normalized().items():
        pins[name] = ver
    try:
        for name, ver in pins_from_env().items():
            pins[name] = ver
    except ValueError as exc:
        click.echo(f"Error: invalid lock pin environment: {exc}", err=True)
        sys.exit(1)
    if cfg.package_pins and is_verbose:
        click.echo(
            f"VERBOSE: TOML package pins -> {cfg.merged_package_pins_normalized()}",
            err=True,
        )

    # --- SETUP ENVIRONMENT ---
    env = os.environ.copy()

    # Fallback imports
    try:
        site_packages = list(site.getsitepackages())
        user_site = site.getusersitepackages()
        if isinstance(user_site, str):
            site_packages.append(user_site)
        else:
            site_packages.extend(user_site)
        env["RGPYCRUMBS_PARENT_SITE_PACKAGES"] = os.pathsep.join(site_packages)
    except (AttributeError, ImportError):
        pass

    # CLI owns dependency resolution for dispatched scripts:
    # - uv run → PEP 723 header deps (+ optional lock/SBOM constraints)
    # - in-env  → ensure_import cache installs for heavies (jax, adjustText)
    env["RGPYCRUMBS_AUTO_DEPS"] = resolve_auto_deps_default(config=cfg)
    env["RGPKGS_AUTO_DEPS"] = env["RGPYCRUMBS_AUTO_DEPS"]

    if pins:
        # ensure_import expects normalized keys; write all known env aliases
        from rgpycrumbs.locks import PINS_ENV_LEGACY

        try:
            pins = checked_pins(pins)
        except ValueError as exc:
            click.echo(f"Error: invalid package pin: {exc}", err=True)
            sys.exit(1)
        pin_json = json.dumps(pins)
        env[PINS_ENV] = pin_json
        env[PINS_ENV_LEGACY] = pin_json
        env[SBOM_PINS_ENV] = pin_json

    force_uv = resolve_force_uv(is_dev=is_dev, config=cfg)
    use_in_env = _prefer_in_env_interpreter(is_dev, force_uv=force_uv)
    with contextlib.ExitStack() as resources:
        report = None
        if no_cite or any(arg in {"--help", "-h", "--version"} for arg in script_args):
            env["NO_CITE"] = "1"
        else:
            report = Path(resources.enter_context(tempfile.TemporaryDirectory()))
            env["_RG_TOOL_REFERENCES"] = str(report)
        if use_in_env:
            if not is_dev and shutil.which("uv") is None and not _in_env_stack_ready():
                click.echo(
                    "--> uv is not on PATH, so the script runs in the active "
                    "interpreter, which lacks its dependencies; install uv (or the "
                    "packages the script's header lists)",
                    err=True,
                )
            extra = env.get("PYTHONPATH", "").split(os.pathsep)
            env["PYTHONPATH"] = os.pathsep.join(
                [str(PACKAGE_ROOT.parent), *filter(None, extra)]
            )
            command = [sys.executable, str(script_path), *script_args]
            if is_verbose or (not is_dev and _in_env_stack_ready()):
                click.echo(
                    "--> Using active interpreter (readcon/plot stack present or --dev)",
                    err=True,
                )
        else:
            command = ["uv", "run"]
            for source in _uv_editable_sources():
                command.extend(["--with-editable", str(source)])
            # --script: uv reads the file's PEP 723 header. A uvx install puts
            # the file inside uv's cache, which uv 0.12 refuses as a project
            # directory even with --no-project, so the file runs from a copy in
            # a temporary directory.
            run_path = script_path
            if os.path.isfile(script_path):
                script_copy_dir = Path(
                    resources.enter_context(
                        tempfile.TemporaryDirectory(prefix="rgpycrumbs-script-")
                    )
                )
                # Keep the group directory, so the path still names the script.
                run_path = script_copy_dir / script_path.parent.name / script_path.name
                run_path.parent.mkdir()
                shutil.copy2(script_path, run_path)
                _expose_package(env, script_copy_dir)
                if pins:
                    lines = pins_to_constraint_lines(pins)
                    _apply_script_pins(run_path, lines)
                    # Nested uv pip calls also accept a requirements constraint file.
                    constraints_path = script_copy_dir / "constraints.txt"
                    constraints_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    env["UV_CONSTRAINT"] = str(constraints_path)
            command.extend(["--no-project", "--script", str(run_path), *script_args])

        # Forward arguments verbatim to the script. Values may contain credentials.
        if is_verbose:
            invocation = command[: len(command) - len(script_args)]
            invocation.extend(_verbose_arguments(script_path, script_args))
            click.echo(f"VERBOSE: Resolved script path -> {script_path}", err=True)
            click.echo(
                f"VERBOSE: Constructed command -> {' '.join(invocation)}", err=True
            )
        else:
            tool = script_name.removesuffix(".py").replace("_", "-")
            click.echo(f"--> Dispatching to: rgpycrumbs {group} {tool}", err=True)

        try:
            subprocess.run(command, check=True, env=env)  # noqa: S603
        except FileNotFoundError:
            click.echo("Error: 'uv' command not found. Is it installed?", err=True)
            sys.exit(1)
        except subprocess.CalledProcessError as e:
            sys.exit(e.returncode)
        except KeyboardInterrupt:
            sys.exit(130)
        if report is not None:
            _report_references(report, cite_dir)


def _make_script_command(group_name: str, script_stem: str) -> click.Command:
    """Creates a click command that dispatches to a PEP 723 script.

    For full option help, run the script directly:
        python -m rgpycrumbs.<group>.<script> --help
    """
    display_name = script_stem.replace("_", "-")

    @click.command(
        name=display_name,
        context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
        add_help_option=False,  # Pass --help to underlying script
    )
    @_citation_options
    @click.pass_context
    def cmd(ctx, no_cite, cite_dir):
        # Retrieve flags safely from the parent context
        is_dev = ctx.obj.get("is_dev", False) if ctx.obj else False
        is_verbose = ctx.obj.get("is_verbose", False) if ctx.obj else False
        lock_path = ctx.obj.get("lock_path") if ctx.obj else None
        sbom_path = ctx.obj.get("sbom_path") if ctx.obj else None

        # Pass through --help to underlying script
        if "--help" in ctx.args or "-h" in ctx.args:
            # Run script with --help to show actual options
            _dispatch(
                group_name,
                display_name,
                tuple(ctx.args),
                is_dev=is_dev,
                is_verbose=False,  # Don't add verbose noise to help output
                lock_path=lock_path,
                sbom_path=sbom_path,
            )
            return

        _dispatch(
            group_name,
            display_name,
            tuple(ctx.args),
            is_dev=is_dev,
            is_verbose=is_verbose,
            lock_path=lock_path,
            sbom_path=sbom_path,
            no_cite=no_cite or bool(ctx.obj and ctx.obj.get("no_cite")),
            cite_dir=cite_dir or (ctx.obj or {}).get("cite_dir"),
        )

    cmd.help = f"""Run the {display_name} script.

For full option documentation, run:
    python -m rgpycrumbs.{group_name}.{display_name} --help

Or use --help flag which will be passed to the script:
    rgpycrumbs {group_name} {display_name} --help
"""
    return cmd


@click.group()
@click.option(
    "--dev",
    is_flag=True,
    help="Run using sys.executable instead of 'uv run' for local development.",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Print script paths and command names with argument values redacted.",
)
@click.option(
    "--lock",
    "lock_path",
    type=click.Path(path_type=str),
    default=None,
    help=(
        "Optional lock path: uv.lock, PEP 751 pylock.toml, or CycloneDX JSON. "
        "Precedence: CLI > env RGPKGS_LOCK > project rgpkgs.toml > "
        "~/.config/rgpkgs/config.toml (suite-wide). Missing path fails clearly."
    ),
)
@click.option(
    "--sbom",
    "sbom_path",
    type=click.Path(path_type=str),
    default=None,
    help=(
        "Alias for --lock (CycloneDX JSON, e.g. eb-stack --sbom-out). "
        "Also set via RGPYCRUMBS_SBOM."
    ),
)
@_citation_options
@click.version_option(package_name="rgpycrumbs")
@click.pass_context
def main(ctx, dev, verbose, lock_path, sbom_path, no_cite, cite_dir):
    """Dispatcher for PEP 723 scripts (preferred entry; not raw uv run).

    Each tool is a self-contained script. Prefer::

        rgpycrumbs eon plt-neb ...
        python -m rgpycrumbs.cli eon plt-neb ...

    Suite config (shared with chemparseplot and other rgpkgs): project
    ``rgpkgs.toml`` and user ``~/.config/rgpkgs/config.toml`` for lock pins
    and dispatch defaults. Legacy ``rgpycrumbs.toml`` paths still work.
    """
    # Ensure ctx.obj is a dictionary so we can store state in it
    ctx.ensure_object(dict)
    ctx.obj["is_dev"] = dev
    ctx.obj["is_verbose"] = verbose
    ctx.obj["lock_path"] = lock_path
    ctx.obj["sbom_path"] = sbom_path
    ctx.obj["no_cite"] = no_cite
    ctx.obj["cite_dir"] = cite_dir


# --- DYNAMIC DISCOVERY ---
# Scan the package directory for subfolders (groups) and register them
_valid_groups = sorted(
    d.name
    for d in PACKAGE_ROOT.iterdir()
    if d.is_dir() and not d.name.startswith(("_", "."))
)

for _group in _valid_groups:
    _file_stems = _get_scripts_in_folder(_group)
    if not _file_stems:
        continue

    # Create a click group for this category
    _group_cmd = click.Group(name=_group, help=f"Tools in the '{_group}' category.")

    for _stem in _file_stems:
        _group_cmd.add_command(_make_script_command(_group, _stem))

    main.add_command(_group_cmd)


@main.command("config")
@click.argument("action", default="show", type=click.Choice(["show"]))
def config_cmd(action: str) -> None:
    """Show merged suite config (rgpkgs.toml + ~/.config/rgpkgs/…)."""
    from rgpycrumbs.config import (
        load_config,
        resolve_auto_deps_default,
        resolve_force_uv,
        resolve_lock_path_layered,
        user_config_path,
    )

    if action != "show":
        return
    try:
        cfg = load_config()
    except (FileNotFoundError, ValueError, ImportError) as exc:
        click.echo(f"Error: {exc}", err=True)
        raise SystemExit(1) from exc

    lock = resolve_lock_path_layered(config=cfg)
    click.echo(f"user_config:     {user_config_path()}")
    click.echo(f"sources:         {', '.join(str(p) for p in cfg.sources) or '(none)'}")
    click.echo(f"lock_path:       {lock or '(none)'}")
    click.echo(f"force_uv:        {resolve_force_uv(is_dev=False, config=cfg)}")
    click.echo(f"auto_deps_def:   {resolve_auto_deps_default(config=cfg)}")
    pins = cfg.merged_package_pins_normalized()
    click.echo(f"package_pins:    {pins or '{}'}")
    if cfg.tool_tables:
        click.echo(f"tool_tables:     {list(cfg.tool_tables)}")


if __name__ == "__main__":
    main()
