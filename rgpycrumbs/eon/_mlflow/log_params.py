"""Logging of eOn configuration parameters to MLflow.

Resolves the eOn INI through rgconf when it is installed, then logs every
parameter to MLflow for full provenance tracking. eon-schema hydrate is the
next backend, and eon-akmc ``ConfigClass`` remains a one-release fallback.

.. versionadded:: 1.1.0
.. versionchanged:: 1.9.x
   Prefer ``eon-schema`` hydrate/catalog; eon-akmc ``ConfigClass`` is a
   one-release fallback only.
.. versionchanged:: 1.10.0
   Try ``rgconf`` ``resolve_ini_detailed`` before ``eon-schema``.
"""

from __future__ import annotations

import configparser
from pathlib import Path
from typing import Any

import mlflow

# Canonical enum tokens whose eOn INI spelling is not snake_case.
_ENUM_INI = {
    "akmcProcessSearch": "akmc",
    "finiteDifference": "finite_differences",
    "hessianFrequencies": "hessian",
    "pointEvaluation": "point",
    "prefactorHtst": "prefactor",
    "temperatureAcceleratedDynamics": "tad",
}
# rgconf 0.6.0 is_user() names, plus userSet. profileDefault, defaultValue,
# schemaDefault, derived, and derivedFromUnset stay non-overrides.
_OVERRIDE_STATUSES = frozenset(
    {
        "explicitlySet",
        "layeredOverride",
        "mutatedMidRun",
        "deprecatedAlias",
        "userSet",
    }
)
_MISSING_NATIVE = "neither rgconf._core nor librgconf_c_abi"
# INI `images` counts intermediates. The canonical value is that count plus 2.
_IMAGE_PLUS_TWO = "total_from_intermediate_plus_2"


def log_config_ini(
    conf_ini: Path = Path("config.ini"),
    *,
    w_artifact: bool = True,
    track_overrides: bool = False,
):
    """Log the hydrated eOn configuration to MLflow.

    Parameters
    ----------
    conf_ini
        Path to the eOn ``config.ini`` file.
    w_artifact
        Whether to log the config file as an MLflow artifact.
    track_overrides
        Whether to separately log parameters that the user explicitly set
        (values present in the INI, not only defaults).

    .. versionadded:: 1.1.0
    """
    conf_ini = Path(conf_ini)
    try:
        _log_via_rgconf(conf_ini, track_overrides=track_overrides, mlflow_mod=mlflow)
    except ImportError:
        try:
            _log_via_eon_schema(
                conf_ini, w_artifact=w_artifact, track_overrides=track_overrides
            )
        except ImportError:
            _log_via_eon_config_fallback(
                conf_ini, w_artifact=w_artifact, track_overrides=track_overrides
            )
        return

    if w_artifact and conf_ini.exists():
        mlflow.log_artifact(str(conf_ini.absolute()), "inputs")


def _camel_to_snake(text: str) -> str:
    chars: list[str] = []
    for index, char in enumerate(text):
        if char.isupper() and index:
            prev = text[index - 1]
            nxt = text[index + 1] if index + 1 < len(text) else ""
            if prev.islower() or prev.isdigit() or (prev.isupper() and nxt.islower()):
                chars.append("_")
        chars.append(char.lower())
    return "".join(chars)


def _enum_to_ini(value: str) -> str:
    """Map a canonical enum token onto the eOn INI spelling."""
    mapped = _ENUM_INI.get(value)
    if mapped is not None:
        return mapped
    return _camel_to_snake(value)


def _ini_aliases(param: dict) -> list[dict[str, Any]]:
    """INI aliases in catalog order. The first is the primary spelling."""
    found: list[dict[str, Any]] = []
    for alias in param.get("aliases") or []:
        if not isinstance(alias, dict) or alias.get("format") != "ini":
            continue
        if alias.get("section") and alias.get("key"):
            found.append(alias)
    return found


def _ini_binding(param: dict) -> tuple[str, str]:
    """Primary INI ``(section, key)`` for one catalog parameter."""
    aliases = _ini_aliases(param)
    if aliases:
        return str(aliases[0]["section"]), str(aliases[0]["key"])
    canonical = str(param.get("key", ""))
    section, sep, key = canonical.partition(".")
    if sep and key:
        return section, key
    name = canonical or "value"
    return name, name


def _via_pair(via: object) -> tuple[str, str] | None:
    """``[Section] key`` from a detailed slot's ``via``, if that is the form."""
    if not isinstance(via, str):
        return None
    text = via.strip()
    if not text.startswith("[") or "]" not in text:
        return None
    section, _, rest = text[1:].partition("]")
    key = rest.strip()
    if " (" in key:
        key = key.split(" (", 1)[0].strip()
    section = section.strip()
    if section and key:
        return section, key
    return None


def _alias_matches(alias: dict[str, Any], pair: tuple[str, str] | None) -> bool:
    if pair is None:
        return False
    return (
        str(alias.get("section") or "").lower() == pair[0].lower()
        and str(alias.get("key") or "").lower() == pair[1].lower()
    )


def _undo_image_plus_two(value: object) -> object:
    """Invert ``total_from_intermediate_plus_2`` back to the INI count."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return value
    if isinstance(value, float) and not value.is_integer():
        return value
    whole = int(value)
    if whole < 2:
        return value
    return whole - 2


def _ini_facing_value(
    param: dict, slot: dict[str, Any], alias: dict[str, Any] | None
) -> object:
    """Render the value as the INI key would show it, not a later canonical form."""
    rendered = _render_param(param, slot.get("value"))
    if (
        alias is not None
        and slot.get("status") in _OVERRIDE_STATUSES
        and alias.get("transform") == _IMAGE_PLUS_TWO
        and _alias_matches(alias, _via_pair(slot.get("via")))
    ):
        return _undo_image_plus_two(rendered)
    return rendered


def _record_rank(user: bool, via_matched: bool, has_alias: bool) -> tuple[int, int, int]:
    """User-set beats a profile or schema default; the alias in ``via`` wins ties."""
    return (int(user), int(via_matched), int(has_alias))


def _render_param(param: dict, value: object) -> object:
    if param.get("kind") == "enum" and isinstance(value, str):
        return _enum_to_ini(value)
    if isinstance(value, bool | int | float | str):
        return value
    if value is None:
        return ""
    if isinstance(value, list | tuple):
        return ",".join(str(item) for item in value)
    return str(value)


def _detailed_slots(payload: dict) -> dict:
    fields = payload.get("fields")
    if isinstance(fields, dict) and "value" not in payload:
        sample = next(iter(fields.values()), None)
        if sample is None or (isinstance(sample, dict) and "value" in sample):
            return fields
    return payload


def _section_headers(text: str) -> list[str]:
    found: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not (
            stripped.startswith("[") and stripped.endswith("]") and len(stripped) > 2
        ):
            continue
        name = stripped[1:-1].strip()
        if name and name not in found:
            found.append(name)
    return found


def _log_via_rgconf(config_file: Path, *, track_overrides: bool, mlflow_mod: Any) -> None:
    """Log hydrated INI parameters through rgconf. Raises ImportError if absent."""
    from rgpycrumbs._aux import ensure_import

    rgconf = ensure_import("rgconf")

    try:
        spec = rgconf.catalog()
        if config_file.exists():
            ini_text = config_file.read_text(encoding="utf-8")
            origin = str(config_file)
        else:
            ini_text = ""
            origin = "<defaults>"
        detailed = rgconf.resolve_ini_detailed("eonLegacyIni", ini_text, origin)
    except RuntimeError as exc:
        if _MISSING_NATIVE in str(exc):
            raise ImportError(str(exc)) from exc
        raise

    slots = _detailed_slots(detailed if isinstance(detailed, dict) else {})
    params = (spec.get("params") or []) if isinstance(spec, dict) else []
    records: dict[str, dict[str, object]] = {}
    for param in params:
        if not isinstance(param, dict):
            continue
        canonical = param.get("key")
        if not isinstance(canonical, str) or not canonical:
            continue
        slot = slots.get(canonical)
        if not isinstance(slot, dict) or "value" not in slot:
            continue
        aliases = _ini_aliases(param)
        pair = _via_pair(slot.get("via"))
        chosen: dict[str, Any] | None = None
        via_matched = False
        for alias in aliases:
            if _alias_matches(alias, pair):
                chosen = alias
                via_matched = True
                break
        if chosen is None and aliases:
            chosen = aliases[0]
        if chosen is not None:
            section, key = str(chosen["section"]), str(chosen["key"])
        else:
            section, key = _ini_binding(param)
        full_key = f"{section}/{key}"
        user = slot.get("status") in _OVERRIDE_STATUSES
        rank = _record_rank(user, via_matched, bool(aliases))
        current = records.get(full_key)
        if current is not None and tuple(current["rank"]) >= rank:
            continue
        records[full_key] = {
            "rank": rank,
            "value": _ini_facing_value(param, slot, chosen),
            "override": user,
        }

    for full_key, record in records.items():
        mlflow_mod.log_param(full_key, record["value"])
        if track_overrides and record["override"]:
            mlflow_mod.log_param(f"Overrides/{full_key}", record["value"])

    if config_file.exists():
        mlflow_mod.set_tag(
            "config.overridden_sections",
            ", ".join(_section_headers(ini_text)),
        )
        mlflow_mod.set_tag("config.hydrate_backend", "rgconf")


def _log_via_eon_schema(
    conf_ini: Path,
    *,
    w_artifact: bool,
    track_overrides: bool,
) -> None:
    from eon_schema.config import hydrate_ini, read_ini

    user: dict[str, dict[str, str]] = {}
    if conf_ini.exists():
        user = read_ini(conf_ini)

    hydrated = hydrate_ini(user)
    for section_name, options in hydrated.items():
        for key_name, val in options.items():
            full_key = f"{section_name}/{key_name}"
            mlflow.log_param(full_key, val)
            if track_overrides and conf_ini.exists():
                if key_name in user.get(section_name, {}):
                    mlflow.log_param(f"Overrides/{full_key}", val)

    if conf_ini.exists():
        mlflow.set_tag("config.overridden_sections", ", ".join(user.keys()))
        mlflow.set_tag("config.hydrate_backend", "eon-schema")

    if w_artifact and conf_ini.exists():
        mlflow.log_artifact(str(conf_ini.absolute()), "inputs")


def _log_via_eon_config_fallback(
    conf_ini: Path,
    *,
    w_artifact: bool,
    track_overrides: bool,
) -> None:
    """Legacy path: full eon-akmc ConfigClass (one-release fallback)."""
    from rgpycrumbs._aux import _import_from_parent_env

    eon_config = _import_from_parent_env("eon.config")
    if eon_config is None:
        raise ImportError(
            "log_config_ini needs rgconf>=0.6 (preferred), eon-schema>=0.2, "
            "or eon-akmc (eon.config) available for fallback.\n"
            "  pip install 'rgpycrumbs[eon]'\n"
            "  # or: pip install 'eon-schema>=0.2'"
        )

    econf = eon_config.ConfigClass()

    hydrated_parser = configparser.ConfigParser(interpolation=None)
    user_parser = configparser.ConfigParser(interpolation=None)

    for section in econf.format:
        if not hydrated_parser.has_section(section.name):
            hydrated_parser.add_section(section.name)
        for config_key in section.keys:
            hydrated_parser.set(section.name, config_key.name, str(config_key.default))

    if conf_ini.exists():
        user_parser.read(str(conf_ini.absolute()))
        hydrated_parser.read(str(conf_ini.absolute()))

    type_getters = {
        "int": hydrated_parser.getint,
        "float": hydrated_parser.getfloat,
        "boolean": hydrated_parser.getboolean,
        "string": hydrated_parser.get,
    }

    for section in econf.format:
        section_name = section.name
        for config_key in section.keys:
            key_name = config_key.name
            full_key = f"{section_name}/{key_name}"
            getter = type_getters.get(config_key.kind, hydrated_parser.get)

            try:
                val = getter(section_name, key_name)
                mlflow.log_param(full_key, val)

                if track_overrides:
                    if user_parser.has_option(section_name, key_name):
                        mlflow.log_param(f"Overrides/{full_key}", val)

            except (ValueError, configparser.Error):
                raw_val = hydrated_parser.get(section_name, key_name, raw=True)
                mlflow.log_param(full_key, raw_val)
                if track_overrides:
                    if user_parser.has_option(section_name, key_name):
                        mlflow.log_param(f"Overrides/{full_key}", raw_val)

    if conf_ini.exists():
        overridden_sections = ", ".join(user_parser.sections())
        mlflow.set_tag("config.overridden_sections", overridden_sections)
        mlflow.set_tag("config.hydrate_backend", "eon-akmc-fallback")

    if w_artifact and conf_ini.exists():
        mlflow.log_artifact(str(conf_ini.absolute()), "inputs")
