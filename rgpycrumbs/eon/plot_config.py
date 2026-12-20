# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Declarative TOML plot configuration for eOn CLIs.

Shared style/render knobs live under ``[shared]`` (or at the top level).
Command-specific inputs/outputs live under ``[neb]``, ``[min]``, or ``[saddle]``.

Merge order (later wins for explicit CLI overrides only)::

    shared defaults < command defaults < flat file keys < [shared] and [command]
    < Click parameters whose source is not DEFAULT

.. versionadded:: 1.8.2
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - py3.10 fallback for library import
    try:
        import tomli as tomllib
    except ImportError as exc:  # pragma: no cover
        msg = "Reading plot config on Python <3.11 requires tomli"
        raise ImportError(msg) from exc

# Keys that are shared across plot entry points (style / render / energy).
SHARED_KEYS: frozenset[str] = frozenset(
    {
        "energy_unit",
        "theme",
        "dpi",
        "figsize",
        "facecolor",
        "fontsize_base",
        "strip_renderer",
        "xyzrender_config",
        "strip_spacing",
        "strip_dividers",
        "strip_zoom",
        "rotation",
        "perspective_tilt",
        "ira_kmax",
        "surface_type",
        "support_radius",
        "project_path",
        "plot_structures",
        "auto_thin",
        "max_surface_points",
        "verbose",
    }
)

# Multiplies the IRA basis cutoff. 1.8 is the factor IRA uses for
# similar structures. A larger factor widens the rotation search.
IRA_KMAX_DEFAULT = 1.8

SHARED_DEFAULTS: dict[str, Any] = {
    "energy_unit": "eV",
    "theme": "ruhi",
    "dpi": 200,
    "figsize": (5.37, 5.37),
    "facecolor": None,
    "fontsize_base": None,
    "strip_renderer": "xyzrender",
    "xyzrender_config": "paton",
    "strip_spacing": 1.5,
    "strip_dividers": False,
    "strip_zoom": None,
    "rotation": "auto",
    "perspective_tilt": 0.0,
    "ira_kmax": IRA_KMAX_DEFAULT,
    "surface_type": "rbf",
    "support_radius": None,
    "project_path": True,
    "plot_structures": "none",
    "auto_thin": False,
    "max_surface_points": 64,
    "verbose": False,
}

COMMAND_DEFAULTS: dict[str, dict[str, Any]] = {
    "neb": {
        "plot_type": "profile",
        "title": "NEB Path",
        "source": "eon",
        "landscape_mode": "surface",
        "landscape_path": "all",
        "rc_mode": "path",
        "surface_type": "rbf",
        "show_pts": True,
        "plot_mode": "energy",
        "normalize_rc": False,
        "highlight_last": True,
        "spline_method": "hermite",
        "zoom_ratio": 0.5,
        "show_legend": True,
        "show_evolution": False,
        "force_recompute": False,
        "input_dat_pattern": "neb_*.dat",
        "trace_step": None,
        "input_path_pattern": "neb_path_*.con",
        "sp_file": None,
        "atlas_dir": None,
        "interactive_html": None,
        "contact_cutoff": None,
        "color_by_id": False,
        "cache_file": ".neb_landscape.parquet",
    },
    "min": {
        "plot_type": "profile",
        "prefix": "minimization",
        "surface_type": "grad_matern",
        "plot_structures": "none",
        "auto_thin": False,
        "max_surface_points": 64,
    },
    "saddle": {
        "plot_type": "profile",
        "surface_type": "grad_matern",
        "plot_structures": "none",
    },
}

# Config keys that should become pathlib.Path (scalars or lists).
_PATH_KEYS: frozenset[str] = frozenset(
    {
        "con_file",
        "sp_file",
        "input_h5",
        "input_traj",
        "corpus",
        "output_file",
        "atlas_dir",
        "interactive_html",
        "output",
        "cache_file",
        "peak_dir",
        "ref_product",
        "job_dir",
    }
)

_LIST_PATH_KEYS: frozenset[str] = frozenset({"job_dir"})


def _bool_keys() -> frozenset[str]:
    keys = {
        key
        for source in (SHARED_DEFAULTS, *COMMAND_DEFAULTS.values())
        for key, value in source.items()
        if isinstance(value, bool)
    }
    keys.add("fixed_scale")
    return frozenset(keys)


_BOOL_KEYS: frozenset[str] = _bool_keys()


def _unquote(text: str) -> str:
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1].strip()
    return text


def _as_bool(value: Any) -> bool | None:
    """Same spellings as suite config: true/yes/on/1 and false/no/off/0."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, float) and value in (0.0, 1.0):
        return value == 1.0
    text = _unquote(str(value).strip()).lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off", ""}:
        return False
    return None


def load_plot_config(path: str | Path) -> dict[str, Any]:
    """Load a TOML plot config file into a plain dict of sections."""
    config_path = Path(path)
    raw = config_path.read_bytes()
    data = tomllib.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        msg = f"Plot config root must be a table, got {type(data).__name__}"
        raise ValueError(msg)
    return data


def _coerce_value(key: str, value: Any) -> Any:
    if value is None:
        return None
    if key in _BOOL_KEYS:
        parsed = _as_bool(value)
        if parsed is None:
            msg = f"Invalid boolean for {key}: {value!r}"
            raise ValueError(msg)
        return parsed
    if key == "figsize" and isinstance(value, (list, tuple)) and len(value) == 2:
        return (float(value[0]), float(value[1]))
    if key in _LIST_PATH_KEYS:
        if isinstance(value, (str, Path)):
            value = [_unquote(value.strip()) if isinstance(value, str) else value]
        elif not isinstance(value, (list, tuple)):
            msg = f"{key} must be a path or a list of paths"
            raise ValueError(msg)
        paths = []
        for item in value:
            if item is None:
                continue
            resolved = _unquote(item.strip()) if isinstance(item, str) else item
            paths.append(Path(resolved))
        return paths
    if key in _PATH_KEYS:
        if isinstance(value, str):
            value = _unquote(value.strip())
        return Path(value)
    if key == "label" and isinstance(value, str):
        return (value,)
    if key == "label" and isinstance(value, list):
        return tuple(value)
    return value


def _flatten_section(section: dict[str, Any]) -> dict[str, Any]:
    return {key: _coerce_value(key, value) for key, value in section.items()}


def extract_config_layers(
    data: dict[str, Any], command: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a loaded TOML mapping into shared and command-specific layers."""
    shared: dict[str, Any] = {}
    command_layer: dict[str, Any] = {}

    # Flat keys first so a later [shared] or [command] table overrides them.
    for key, value in data.items():
        if key in {"shared", "neb", "min", "saddle"}:
            continue
        if isinstance(value, dict):
            continue
        coerced = _coerce_value(key, value)
        if key in SHARED_KEYS:
            shared[key] = coerced
        else:
            command_layer[key] = coerced

    shared_block = data.get("shared")
    if isinstance(shared_block, dict):
        shared.update(_flatten_section(shared_block))

    command_block = data.get(command)
    if isinstance(command_block, dict):
        command_layer.update(_flatten_section(command_block))
    return shared, command_layer


def merge_plot_settings(
    command: str,
    *,
    config_path: str | Path | None = None,
    config_data: dict[str, Any] | None = None,
    cli_overrides: dict[str, Any] | None = None,
    passthrough: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the resolved settings mapping for a plot command.

    Parameters
    ----------
    command
        One of ``neb``, ``min``, ``saddle``.
    config_path
        Optional TOML file path (ignored when *config_data* is given).
    config_data
        Already-loaded TOML mapping (for tests).
    cli_overrides
        Parameters explicitly set on the CLI (non-default Click source).
    passthrough
        Remaining Click parameter values (defaults) used to fill gaps for
        command-specific path/identity options that are not in the schema.
    """
    if command not in COMMAND_DEFAULTS:
        msg = f"Unknown plot command {command!r}; expected neb|min|saddle"
        raise ValueError(msg)

    settings: dict[str, Any] = {}
    settings.update(SHARED_DEFAULTS)
    settings.update(COMMAND_DEFAULTS[command])

    data = config_data
    if data is None and config_path is not None:
        data = load_plot_config(config_path)
    if data is not None:
        shared_layer, command_layer = extract_config_layers(data, command)
        settings.update(shared_layer)
        settings.update(command_layer)

    if cli_overrides:
        for key, value in cli_overrides.items():
            # None may clear an optional color or a command path. It must not
            # wipe a numeric or boolean shared default such as dpi or energy_unit.
            if (
                value is None
                and key
                not in {
                    "facecolor",
                    "fontsize_base",
                    "strip_zoom",
                    "support_radius",
                }
                and (
                    key in SHARED_KEYS or key in _BOOL_KEYS or key == "max_surface_points"
                )
            ):
                continue
            settings[key] = _coerce_value(key, value)

    if passthrough:
        for key, value in passthrough.items():
            if key in settings:
                continue
            settings[key] = value

    # Normalize job_dir / label sequences for single-ended plotters.
    if "job_dir" in settings and settings["job_dir"] is not None:
        jd = settings["job_dir"]
        if isinstance(jd, (str, Path)):
            jd = [jd]
        settings["job_dir"] = tuple(Path(p) for p in jd if p is not None)

    if "label" in settings and settings["label"] is not None:
        lab = settings["label"]
        if isinstance(lab, str):
            lab = [lab]
        if isinstance(lab, (list, tuple)):
            settings["label"] = tuple(lab)

    return settings


def click_nondefault_overrides(ctx: Any, params: dict[str, Any]) -> dict[str, Any]:
    """Return Click parameters whose source is not the decorator default."""
    from click.core import ParameterSource

    overrides: dict[str, Any] = {}
    for name, value in params.items():
        if name == "config":
            continue
        try:
            source = ctx.get_parameter_source(name)
        except Exception:  # pragma: no cover - older click
            continue
        if source is not None and source != ParameterSource.DEFAULT:
            overrides[name] = value
    return overrides


def resolve_from_click(
    command: str,
    ctx: Any,
    *,
    config: str | Path | None,
    **params: Any,
) -> dict[str, Any]:
    """Resolve settings for a Click command callback."""
    overrides = click_nondefault_overrides(ctx, params)
    return merge_plot_settings(
        command,
        config_path=config,
        cli_overrides=overrides,
        passthrough=params,
    )


def surface_fit_config(settings: dict[str, Any]):
    """Build chemparseplot ``SurfaceFitConfig`` from a resolved settings dict.

    Single place that maps TOML / CLI ``auto_thin`` and ``max_surface_points``
    onto the library plot type. Falls back to a tiny namespace if chemparseplot
    is not installed (CLI pure-config tests).
    """
    raw_thin = settings.get("auto_thin", SHARED_DEFAULTS["auto_thin"])
    parsed_thin = _as_bool(raw_thin) if raw_thin is not None else None
    auto_thin = SHARED_DEFAULTS["auto_thin"] if parsed_thin is None else parsed_thin
    raw_points = settings.get("max_surface_points", SHARED_DEFAULTS["max_surface_points"])
    if raw_points is None:
        raw_points = SHARED_DEFAULTS["max_surface_points"]
    try:
        max_surface_points = int(raw_points)
    except (TypeError, ValueError) as exc:
        msg = f"Invalid max_surface_points: {raw_points!r}"
        raise ValueError(msg) from exc
    try:
        from chemparseplot.plot.neb import SurfaceFitConfig

        extra = {}
        if settings.get("field_noise") is not None:
            extra["smoothing"] = settings["field_noise"]
        if _as_bool(settings.get("fixed_scale")) is True:
            extra["optimize"] = False
        return SurfaceFitConfig(
            auto_thin=auto_thin,
            max_surface_points=max_surface_points,
            **extra,
        )
    except ImportError:  # pragma: no cover
        from types import SimpleNamespace

        return SimpleNamespace(
            auto_thin=auto_thin,
            max_surface_points=max_surface_points,
        )


def _run_with_logging(runner: Any, settings: dict[str, Any]) -> Any:
    """Keep verbose output local to the requested plot, including on failure."""
    if not settings.get("verbose"):
        return runner(settings)
    root = logging.getLogger()
    previous = root.level
    try:
        root.setLevel(logging.DEBUG)
        return runner(settings)
    finally:
        root.setLevel(previous)


def run_plot(
    command: str,
    runner: Any,
    *,
    config: str | Path | None = None,
    **overrides: Any,
) -> Any:
    """Merge settings for ``command`` then call ``runner(settings)``.

    Shared by the library ``plot_*`` entry points. ``runner`` is typically
    ``plot_*_from_settings``.
    """
    from rgpycrumbs._aux import enable_library_auto_deps

    enable_library_auto_deps()
    settings = merge_plot_settings(
        command,
        config_path=config,
        cli_overrides=overrides or None,
    )
    return _run_with_logging(runner, settings)


def run_from_click(
    command: str,
    runner: Any,
    ctx: Any,
    *,
    config: str | Path | None = None,
    **params: Any,
) -> Any:
    """CLI path: ``resolve_from_click`` then ``runner(settings)``.

    A missing input (``FileNotFoundError``) or a bad option combination
    (``ValueError``) from ``runner`` exits through Click with its message,
    not a traceback. The library entry keeps the plain exceptions.
    """
    import click

    settings = resolve_from_click(command, ctx, config=config, **params)
    try:
        return _run_with_logging(runner, settings)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc


def library_plot(command: str, runner: Any) -> Any:
    """Build a keyword-only library entry that shares :func:`run_plot`."""

    def plot(*, config: str | Path | None = None, **overrides: Any) -> Any:
        return run_plot(command, runner, config=config, **overrides)

    plot.__name__ = f"plot_{command}"
    plot.__qualname__ = f"plot_{command}"
    plot.__doc__ = (
        f"Library entry for eOn {command} plots (no Click argv).\n\n"
        f"Same pipeline as ``rgpycrumbs eon plt-{command}``."
    )
    return plot


MINIMAL_CONFIG_EXAMPLE = """\
# Minimal rgpkgs eOn plot config (TOML)
# Use: rgpycrumbs eon plt-neb --config plot.toml
#      rgpycrumbs eon plt-min --config plot.toml
#
# Prefer this file for surface-fit knobs instead of growing CLI flags.
# auto_thin defaults to false (opt-in); max_surface_points caps the GP fit set.

[shared]
energy_unit = "eV"
theme = "ruhi"
dpi = 200
figsize = [5.37, 5.37]
strip_renderer = "xyzrender"
xyzrender_config = "paton"
ira_kmax = 1.8
# Surface fit (chemparseplot plot_landscape_surface / single-ended landscapes)
auto_thin = false
max_surface_points = 64

[neb]
con_file = "neb.con"
plot_type = "landscape"
output_file = "neb_landscape.pdf"
title = "NEB path"
plot_structures = "crit_points"
surface_type = "grad_imq"

[min]
job_dir = ["minimization_run"]
plot_type = "landscape"
output = "min_landscape.pdf"
prefix = "minimization"
surface_type = "grad_imq"
# Opt in for dense eOn write_movies force-eval clouds:
# auto_thin = true
# max_surface_points = 64

[saddle]
job_dir = ["saddle_run"]
plot_type = "profile"
output = "saddle_profile.pdf"
"""
