import contextlib
import hashlib
import importlib
import logging
import os
import shutil
import subprocess
import sys
import warnings
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

logger = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    """Hash a file without loading its contents into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_default(value):
    """Give :mod:`json` the Python number of a NumPy scalar."""
    if getattr(value, "ndim", None) == 0:
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


# ---------------------------------------------------------------------------
# Dependency registry
# ---------------------------------------------------------------------------
# Maps importable module names to a pip install spec for ensure_import /
# RGPYCRUMBS_AUTO_DEPS. No feature extras: CLI uses PEP 723 + uv; library uses
# this map. ira_mod/tblite stay pixi-only; ovito stays explicit.
_PLOT_REQUIREMENT = "chemparseplot[neb,plot]>=1.20.0,<2"
_DEPENDENCY_MAP: dict[str, str] = {
    "jax": "jax>=0.4",
    "jaxlib": "jax>=0.4",
    "scipy": "scipy>=1.11",
    "scipy.interpolate": "scipy>=1.11",
    "scipy.optimize": "scipy>=1.11",
    "scipy.spatial": "scipy>=1.11",
    "scipy.spatial.distance": "scipy>=1.11",
    "ase": "ase>=3.22",
    "ase.data": "ase>=3.22",
    "ase.neighborlist": "ase>=3.22",
    "adjustText": "adjustText>=1.0",
    "chemparseplot": _PLOT_REQUIREMENT,
    "chemparseplot.plot": _PLOT_REQUIREMENT,
    "chemparseplot.plot.chemgp": _PLOT_REQUIREMENT,
    "chemparseplot.plot.descriptor": _PLOT_REQUIREMENT,
    "chemparseplot.plot.neb": _PLOT_REQUIREMENT,
    "chemparseplot.plot.optimization": _PLOT_REQUIREMENT,
    "chemparseplot.plot.qmcpack": _PLOT_REQUIREMENT,
    "chemparseplot.plot.surrogate": _PLOT_REQUIREMENT,
    "chemparseplot.parse": _PLOT_REQUIREMENT,
    "chemparseplot.parse.descriptor": _PLOT_REQUIREMENT,
    "chemparseplot.parse.eon.neb": _PLOT_REQUIREMENT,
    "readcon": "readcon>=0.17.1",
    "readcon_ops": "readcon-ops>=0.1.1",
    "h5py": "h5py",
    "matplotlib": "matplotlib>=3.7",
    "matplotlib.pyplot": "matplotlib>=3.7",
    "pandas": "pandas>=2.0",
    "polars": "polars>=1.0",
    "eon_schema": "eon-schema>=0.2.0",
    "eon_schema.config": "eon-schema>=0.2.0",
    "rgconf": "rgconf>=0.6.0",
    # Structure strips (chemparseplot uses Python API, not PATH binary)
    "xyzrender": "xyzrender>=0.3.8",
}

# CPU-only pip spec overrides for packages with heavy GPU backends.
# Applied when no CUDA device is detected to avoid pulling hundreds of
# megabytes of CUDA libraries.
_CPU_OVERRIDES: dict[str, str] = {
    "jax": "jax[cpu]>=0.4",
    "jaxlib": "jax[cpu]>=0.4",
}

# Cache the result of the CUDA probe so it runs at most once per process.
_cuda_available: bool | None = None


def warn_on_direct_script_import(
    module_name: str,
    cli_hint: str,
    *,
    auto_env: str = "RGPYCRUMBS_AUTO_DEPS",
    parent_env: str = "RGPYCRUMBS_PARENT_SITE_PACKAGES",
    suppress_env: str = "RGPYCRUMBS_SUPPRESS_SCRIPT_IMPORT_WARNING",
) -> None:
    """Warn when a PEP 723 script module is imported directly.

    The warning is suppressed for normal script execution (``__main__``),
    when the dependency-resolution environment contract is already present,
    or when the caller opts out explicitly.
    """
    if module_name == "__main__":
        return
    if os.environ.get(suppress_env, "").strip() == "1":
        return
    if os.environ.get(parent_env, "").strip():
        return
    if os.environ.get(auto_env, "").strip() == "1":
        return
    if _auto_deps_enabled():
        return
    warnings.warn(
        (
            f"{module_name} is a dispatched PEP 723 script. Direct imports bypass the "
            "normal rgpycrumbs dispatcher path and its dependency-resolution setup. "
            f"Prefer `{cli_hint}` or `uv run <script>.py`. If you intentionally import "
            f"this module directly, set {auto_env}=1 to allow auto-resolved deps, or "
            f"{suppress_env}=1 to silence this warning."
        ),
        stacklevel=2,
    )


# Keep in sync with rgpycrumbs.config.AUTO_DEPS_ENVS and the spellings in
# rgpycrumbs.config._env_flag_any (avoid importing config from _aux:
# ensure_import is used during early bootstrap / circular paths).
_AUTO_DEPS_ENVS = ("RGPKGS_AUTO_DEPS", "RGPYCRUMBS_AUTO_DEPS")
_TRUE_ENV_VALUES = frozenset({"1", "on", "true", "yes"})
_FALSE_ENV_VALUES = frozenset({"0", "false", "no", "off"})


def _auto_deps_enabled() -> bool:
    """True when suite AUTO_DEPS opt-in is set (RGPKGS_* first, then legacy).

    Library callers should set ``RGPKGS_AUTO_DEPS=1`` (ecosystem name).
    ``RGPYCRUMBS_AUTO_DEPS`` remains as a legacy alias. CLI dispatch still
    materializes the resolved default into the process env before scripts run.

    Does **not** change the PEP 723 + uv isolation design for CLIs, and does
    not enable auto-install unless an env flag is ``1``, ``true``, ``yes`` or
    ``on`` (any case). The first variable set to a recognized value wins.
    """
    for name in _AUTO_DEPS_ENVS:
        raw = os.environ.get(name, "").strip().lower()
        if raw in _TRUE_ENV_VALUES:
            return True
        if raw in _FALSE_ENV_VALUES:
            return False
    return False


def enable_library_auto_deps() -> None:
    """Default AUTO_DEPS for library plot APIs (match CLI dispatch).

    CLI sets ``RGPYCRUMBS_AUTO_DEPS`` from config (default on) before running
    scripts. Direct ``from rgpycrumbs.eon import plot_neb`` never did, so
    ``ensure_import("jax")`` / ``adjustText`` failed unless the host pinned
    them. Call this at library plot entry before heavy imports.
    """
    for name in ("RGPYCRUMBS_AUTO_DEPS", "RGPKGS_AUTO_DEPS"):
        if os.environ.get(name, "").strip() != "":
            return
    try:
        from rgpycrumbs.config import resolve_auto_deps_default

        os.environ["RGPYCRUMBS_AUTO_DEPS"] = resolve_auto_deps_default()
    except Exception:  # pragma: no cover - config optional at bootstrap
        os.environ["RGPYCRUMBS_AUTO_DEPS"] = "1"


def _has_cuda() -> bool:
    """Return True when a usable NVIDIA GPU is present.

    Checks for ``nvidia-smi`` on PATH and verifies it exits cleanly. The
    result is cached for the lifetime of the process.
    """
    global _cuda_available
    if _cuda_available is not None:
        return _cuda_available
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi is None:
        _cuda_available = False
        return False
    try:
        subprocess.run(  # noqa: S603
            [nvsmi],
            check=True,
            capture_output=True,
            timeout=5,
        )
        _cuda_available = True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        _cuda_available = False
    return _cuda_available


def _get_dep_cache_dir() -> Path:
    """Return the dependency cache directory of this user and interpreter.

    Defaults to ``$XDG_CACHE_HOME/rgpycrumbs/deps/TAG/``
    (typically ``~/.cache/rgpycrumbs/deps/TAG/``). ``TAG`` names the compiled
    modules this interpreter loads, such as ``cpython-312-x86_64-linux-gnu``.
    No other Python version can import them, and machines of different
    architectures can share one home directory.

    .. versionchanged:: 1.20.0
       Each interpreter has its own directory.
    """
    xdg = os.environ.get("XDG_CACHE_HOME", "")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    tag = EXTENSION_SUFFIXES[0].split(".")[1]
    return base / "rgpycrumbs" / "deps" / tag


def _resolve_pip_spec(module_name: str) -> str:
    """Return the pip install spec for *module_name*, respecting CUDA and SBOM pins.

    A lock describes the declared distribution and its required extras.
    A hardware preference can suggest a different distribution only when
    the requested one is unpinned.
    """
    from rgpycrumbs.locks import apply_pin_to_spec, pins_from_env

    spec = _DEPENDENCY_MAP[module_name]
    pins = pins_from_env()
    locked = apply_pin_to_spec(spec, pins)
    if locked != spec:
        return locked
    base_pkg = module_name.split(".", maxsplit=1)[0]
    if base_pkg in _CPU_OVERRIDES and not _has_cuda():
        return apply_pin_to_spec(_CPU_OVERRIDES[base_pkg], pins)
    return spec


# Only the version declared at this revision can satisfy an exact lock pin.
_UNPUBLISHED_GIT = {
    "readcon-ops": (
        "0.1.1",
        (
            "git+https://github.com/lode-org/readcon-ops.git"
            "@d05ab65b4f15b5fe0019cb684e060a3c3e60b948"
        ),
    ),
}


def _install_spec(package_spec: str) -> str:
    """Return the pip spec actually passed to uv, including unpublished git pins."""
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.utils import canonicalize_name

    requirement = Requirement(package_spec)
    source = _UNPUBLISHED_GIT.get(canonicalize_name(requirement.name))
    if requirement.url or source is None:
        return package_spec
    version, url = source
    if version not in requirement.specifier:
        return package_spec
    requirement.specifier = SpecifierSet()
    requirement.url = url
    return str(requirement)


def _uv_install(package_spec: str, target: Path) -> None:
    """Install *package_spec* into *target* using uv (falling back to pip).

    pip runs only when uv is not on PATH or cannot be started. A uv
    resolution that fails, such as a ``requires-python`` the interpreter
    does not meet, is final: pip would reach the same answer, and its
    backtracking on that answer can run for hours.

    Raises ``RuntimeError`` if no installer succeeds.

    .. versionchanged:: 1.11.1
       A failed uv install no longer falls back to pip.
    """
    package_spec = _install_spec(package_spec)
    target.mkdir(parents=True, exist_ok=True)
    for installer in ("uv", "pip"):
        exe = shutil.which(installer)
        if exe is None:
            continue
        cmd = [exe, "pip", "install", "--target", str(target), package_spec]
        if installer == "pip":
            cmd = [exe, "install", "--target", str(target), package_spec]
        logger.info("rgpycrumbs: installing %s via %s", package_spec, installer)
        try:
            subprocess.run(  # noqa: S603
                cmd,
                check=True,
                capture_output=True,
            )
            return
        except subprocess.CalledProcessError as exc:
            logger.debug("%s install failed: %s", installer, exc)
            break
        except OSError as exc:
            logger.debug("%s could not start: %s", installer, exc)
            continue
    msg = f"Failed to install {package_spec}. Ensure uv or pip is available on PATH."
    raise RuntimeError(msg)


def ensure_import(module_name: str):
    """Import *module_name* through a 5-step priority chain.

    1. Current environment (importlib)
    2. Parent environment (RGPYCRUMBS_PARENT_SITE_PACKAGES)
    3. uv cache directory on sys.path
    4. uv/pip install into cache (opt-in via ``RGPKGS_AUTO_DEPS=1`` or
       legacy ``RGPYCRUMBS_AUTO_DEPS=1``)
    5. Raise ImportError with an actionable message

    Returns the imported module object.

    .. versionadded:: 1.3.0
    .. versionchanged:: 1.10.5
       Auto-deps respects ``RGPKGS_AUTO_DEPS`` (ecosystem) as well as the
       legacy ``RGPYCRUMBS_AUTO_DEPS`` name, matching :data:`AUTO_DEPS_ENVS`.
    """
    # Step 1: current env
    try:
        return importlib.import_module(module_name)
    except ImportError:
        pass

    # Step 2: parent env
    mod = _import_from_parent_env(module_name)
    if mod is not None:
        return mod

    # Step 3: keep the cache behind the active environment. A cached
    # dependency can include a second copy of the caller's distribution.
    # Its metadata must agree with the module Python actually imports.
    cache_dir = _get_dep_cache_dir()
    cache_str = str(cache_dir)
    if cache_dir.is_dir() and cache_str not in sys.path:
        sys.path.append(cache_str)
        try:
            return importlib.import_module(module_name)
        except ImportError:
            pass

    # Step 4: auto-install (opt-in; never default-on for library imports)
    if _auto_deps_enabled() and module_name in _DEPENDENCY_MAP:
        spec = _resolve_pip_spec(module_name)
        try:
            _uv_install(spec, cache_dir)
        except RuntimeError:
            # Installer missing or install failed (e.g. requires-python).
            # Fall through to the actionable ImportError below.
            pass
        else:
            importlib.invalidate_caches()
            if cache_str not in sys.path:
                sys.path.append(cache_str)
            try:
                return importlib.import_module(module_name)
            except ImportError:
                pass

    # Step 5: actionable error (no feature extras — pip the dep or AUTO_DEPS)
    if module_name in _DEPENDENCY_MAP:
        spec = _install_spec(_resolve_pip_spec(module_name))

        if module_name in ("jax", "jaxlib"):
            msg = f"""
JAX is required for surface fitting and Gaussian Process models.

Install the package:
  pip install "{spec}"

Or enable auto-install (CLI dispatch does this by default):
  export RGPKGS_AUTO_DEPS=1
  # legacy alias: RGPYCRUMBS_AUTO_DEPS=1

For GPU support:
  pip install "jax[cuda12]"  # CUDA 12
  pip install "jax[cuda11]"  # CUDA 11

See: https://jax.readthedocs.io/en/latest/installation.html
"""
        else:
            msg = (
                f"Module '{module_name}' is required.\n\n"
                f"Install with:\n"
                f'  pip install "{spec}"\n\n'
                f"Or enable auto-install:\n"
                f"  export RGPKGS_AUTO_DEPS=1\n"
                f"  # legacy alias: RGPYCRUMBS_AUTO_DEPS=1"
            )
    else:
        msg = (
            f"Module '{module_name}' is not installed and is not part of "
            "rgpycrumbs' default auto-resolved dependency set. "
            "Use pixi for ira_mod/tblite, and install heavy optional "
            "tools such as ovito explicitly in the active environment."
        )
    raise ImportError(msg)


class _LazyModule:
    """Proxy that defers ``ensure_import`` until first attribute access.

    After resolution the proxy replaces its own ``__dict__`` with the real
    module's attributes so subsequent access carries zero overhead.

    .. versionadded:: 1.3.0
    """

    def __init__(self, module_name: str):
        object.__setattr__(self, "_module_name", module_name)
        object.__setattr__(self, "_module", None)

    def _resolve(self):
        mod = object.__getattribute__(self, "_module")
        if mod is None:
            name = object.__getattribute__(self, "_module_name")
            mod = ensure_import(name)
            object.__setattr__(self, "_module", mod)
        return mod

    def __getattr__(self, attr):
        return getattr(self._resolve(), attr)

    def __repr__(self):
        name = object.__getattribute__(self, "_module_name")
        mod = object.__getattribute__(self, "_module")
        if mod is None:
            return f"<LazyModule '{name}' (unresolved)>"
        return repr(mod)


def lazy_import(module_name: str) -> _LazyModule:
    """Return a lazy proxy for *module_name*.

    The actual import (via :func:`ensure_import`) is deferred until the
    first attribute access on the returned object.

    .. versionadded:: 1.3.0
    """
    return _LazyModule(module_name)


def getstrform(pathobj):
    """Return the absolute path as a string.

    .. versionadded:: 0.0.1
    """
    return str(pathobj.absolute())


def get_gitroot():
    """Return the root of the current git repository as a Path.

    .. versionadded:: 0.0.1
    """
    git_path = shutil.which("git") or "git"
    gitroot = Path(
        subprocess.run(  # noqa: S603
            [git_path, "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            cwd=Path.cwd(),
        )
        .stdout.decode("utf-8")
        .strip()
    )
    return gitroot


@contextlib.contextmanager
def switchdir(path):
    """Context manager that temporarily changes the working directory.

    .. versionadded:: 0.0.1
    """
    curpath = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(curpath)


def _import_from_parent_env(module_name: str):
    """
    Import a module from parent interpreter's site-packages as a fallback.
    Uses importlib to correctly handle nested modules (e.g. 'tblite.interface').
    """
    # 1. Try current environment
    try:
        return importlib.import_module(module_name)
    except ImportError:
        pass

    # 2. Check parent environment
    parent_paths = os.environ.get("RGPYCRUMBS_PARENT_SITE_PACKAGES", "")
    if not parent_paths:
        return None

    # 3. Temporarily extend sys.path
    # Filter out empty strings and paths already in sys.path
    paths_to_add = [p for p in parent_paths.split(os.pathsep) if p and p not in sys.path]
    sys.path.extend(paths_to_add)

    try:
        # importlib.import_module returns the actual leaf module (interface)
        # __import__ would have returned the top-level package (tblite)
        return importlib.import_module(module_name)
    except ImportError:
        return None
    finally:
        # Clean up sys.path
        for p in paths_to_add:
            try:
                sys.path.remove(p)
            except ValueError:
                pass
