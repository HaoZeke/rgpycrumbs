# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
# SPDX-License-Identifier: MIT
"""Consume Python lock files / SBOMs as install pins for dispatch + AUTO_DEPS.

Supported formats (auto-detected by path/content):

* **PEP 751** ``pylock.toml`` / ``pylock.*.toml`` — standards-track lock
* **uv.lock** — uv native TOML lock (``[[package]]``)
* **CycloneDX JSON** — e.g. eb-stack ``--sbom-out`` or ``uv export --format cyclonedx1.5``

rgpycrumbs does **not** generate these files. When a path is provided via
``RGPYCRUMBS_LOCK`` / ``--lock`` (or the SBOM aliases), PyPI packages become
``name==version`` constraints for ``uv run`` and ``ensure_import``.

Non-Python / non-PyPI entries (e.g. eb-stack ``pkg:generic/...``) are skipped.

.. versionadded:: 1.9.13
.. versionchanged:: 1.9.14
   Also accept PEP 751 pylock and uv.lock (not only CycloneDX).
"""

from __future__ import annotations

import json
import re
import sys
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from packaging.requirements import Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet

_TOML_IMPORT_ERROR: BaseException | None = None
if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError as exc:  # pragma: no cover
        tomllib = None  # type: ignore[assignment]
        _TOML_IMPORT_ERROR = exc
    else:
        _TOML_IMPORT_ERROR = None

# Primary path env (any supported format). Ecosystem name first.
LOCK_PATH_ENV = "RGPKGS_LOCK"
LOCK_PATH_ENV_LEGACY = "RGPYCRUMBS_LOCK"
# Backward-compatible alias (CycloneDX or any format — same loader).
SBOM_PATH_ENV = "RGPYCRUMBS_SBOM"
# JSON object {normalized_name: version} for child ensure_import / AUTO_DEPS.
PINS_ENV = "RGPKGS_LOCK_PINS"
PINS_ENV_LEGACY = "RGPYCRUMBS_LOCK_PINS"
# Older SBOM-era name still read (dispatch writes all).
SBOM_PINS_ENV = "RGPYCRUMBS_SBOM_PINS"

_PYLOCK_NAME = re.compile(r"^pylock(\.[^.]+)?\.toml$", re.IGNORECASE)


class LockFormat(str, Enum):
    PYLOCK = "pylock"
    UV_LOCK = "uv.lock"
    CYCLONEDX = "cyclonedx"
    UNKNOWN = "unknown"


def normalize_pypi_name(name: str) -> str:
    """PEP 503-ish name normalization for pin lookups."""
    return re.sub(r"[-_.]+", "-", name).lower()


# One requirement token. Pip treats a requirements line starting with "-" as
# an option, and a line break (including U+2028 / vertical tab) as a new line.
_PIN_NAME = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_PIN_VERSION = re.compile(r"^[0-9][A-Za-z0-9.!+_-]*\Z")


def validate_pin(name: str, version: str) -> tuple[str, str]:
    """Reject a pin pip would read as an option or as more than one line."""
    name = str(name).strip()
    version = str(version).strip()
    if not _PIN_NAME.fullmatch(name) or not _PIN_VERSION.fullmatch(version):
        raise ValueError(f"unsafe package pin {name!r}=={version!r}")
    try:
        SpecifierSet(f"=={version}")
    except InvalidSpecifier as exc:
        raise ValueError(f"unsafe package pin {name!r}=={version!r}") from exc
    return name, version


def checked_pins(pins: dict[str, str]) -> dict[str, str]:
    """Normalized pins whose constraint lines are a single ``name==version``."""
    out: dict[str, str] = {}
    for name, version in pins.items():
        _store_pin(out, name, version)
    return out


def _store_pin(pins: dict[str, str], name: object, version: object) -> None:
    if isinstance(name, bool) or isinstance(version, bool):
        raise ValueError(f"unsafe package pin {name!r}=={version!r}")
    if isinstance(name, float) or isinstance(version, float):
        raise ValueError(f"unsafe package pin {name!r}=={version!r}")
    if isinstance(name, int):
        name = str(name)
    if isinstance(version, int):
        version = str(version)
    if not isinstance(name, str) or not isinstance(version, str):
        raise ValueError(f"unsafe package pin {name!r}=={version!r}")
    if name == "" or version == "":
        return
    key, ver = validate_pin(normalize_pypi_name(name), version)
    prev = pins.get(key)
    if prev is not None and prev != ver:
        raise ValueError(f"conflicting lock pins for {key!r}: {prev!r} and {ver!r}")
    pins[key] = ver


def package_name_from_spec(pip_spec: str) -> str:
    """Return the distribution name from a pip requirement string."""
    return Requirement(pip_spec).name


def _require_tomllib() -> Any:
    if tomllib is None:  # pragma: no cover
        msg = "Reading TOML lock files requires Python 3.11+ tomllib or the tomli package"
        raise ImportError(msg) from _TOML_IMPORT_ERROR
    return tomllib


def _pin_from_purl(purl: str) -> tuple[str, str] | None:
    """Parse ``pkg:pypi/name@version`` (optional ``?`` qualifiers and ``#`` subpath).

    Percent escapes in the name and the version are decoded in either case.
    Scheme case is ignored. A ``#`` fragment is not part of the version.

    .. versionchanged:: 1.14.0
       Versions are decoded too, so ``2.5.1%2Bcpu`` pins ``2.5.1+cpu``.
    """
    if not isinstance(purl, str):
        return None
    prefix = "pkg:pypi/"
    if not purl.lower().startswith(prefix):
        return None
    rest = purl[len(prefix) :]
    rest = rest.split("#", 1)[0].split("?", 1)[0]
    if "@" not in rest:
        return None
    name, version = rest.rsplit("@", maxsplit=1)
    name = unquote(name.strip())
    version = unquote(version.strip())
    if not name or not version:
        return None
    return name, version


def _http_parts(url: str):
    try:
        part = urlsplit(url.strip())
    except ValueError:
        return None
    if part.scheme not in {"http", "https"} or not part.hostname:
        return None
    return part


def _pypi_index(url: str) -> bool:
    part = _http_parts(url)
    if part is None:
        return False
    host = part.hostname.lower().rstrip(".")
    path = part.path.rstrip("/").lower()
    return host in {"pypi.org", "pypi.python.org"} and path == "/simple"


def _pypi_file(url: str) -> bool:
    part = _http_parts(url)
    if part is None:
        return False
    host = part.hostname.lower().rstrip(".")
    path = part.path.lower()
    if host == "files.pythonhosted.org":
        return path.startswith("/packages/")
    return host in {"pypi.org", "pypi.python.org"} and path.startswith(
        ("/packages/", "/simple/")
    )


def _field_urls(node: object) -> list[str]:
    out: list[str] = []
    items = node if isinstance(node, list) else [node]
    for item in items:
        if isinstance(item, dict):
            url = item.get("url")
            if isinstance(url, str) and url.strip():
                out.append(url.strip())
    return out


def _pylock_index_pkg(pkg: dict[str, Any]) -> bool:
    """Index pins only. VCS, directory, archive, and non-PyPI URLs are skipped."""
    if any(key in pkg for key in ("vcs", "directory", "archive")):
        return False
    urls = _field_urls(pkg.get("sdist")) + _field_urls(pkg.get("wheels"))
    if not any(key in pkg for key in ("sdist", "wheels")):
        return True
    return bool(urls) and all(_pypi_file(url) for url in urls)


_UV_SOURCE_KEYS = {"registry", "virtual", "editable", "git", "path", "directory"}


def _uv_index_pkg(pkg: dict[str, Any]) -> bool:
    """True only for ``source = { registry = <public PyPI simple index> }``."""
    source = pkg.get("source")
    if not isinstance(source, dict) or set(source) != {"registry"}:
        return False
    registry = source.get("registry")
    return isinstance(registry, str) and _pypi_index(registry)


def _uv_doc(doc: dict[str, Any]) -> bool:
    packages = doc.get("package")
    if packages is None:
        packages = []
    if not isinstance(packages, list):
        return False
    for pkg in packages:
        if not isinstance(pkg, dict):
            continue
        source = pkg.get("source")
        if isinstance(source, dict) and _UV_SOURCE_KEYS.intersection(source):
            return True
    return "revision" in doc and ("requires-python" in doc or "manifest" in doc)


def _as_list(doc: dict[str, Any], key: str) -> list[Any]:
    if key not in doc or doc[key] is None:
        return []
    value = doc[key]
    if not isinstance(value, list):
        raise ValueError(f"{key!r} must be an array")
    return value


def _line_key(body: str, key: str) -> bool:
    return re.search(rf"(?m)^{re.escape(key)}\s*=", body) is not None


def detect_lock_format(path: str | Path, text: str | None = None) -> LockFormat:
    """Guess lock format from filename and optional file text."""
    p = Path(path)
    if text is None and p.exists() and not p.is_file():
        return LockFormat.UNKNOWN
    name = p.name.lower()
    if name == "uv.lock":
        return LockFormat.UV_LOCK
    if _PYLOCK_NAME.match(name):
        return LockFormat.PYLOCK
    if name.endswith((".cdx.json", ".cdx")) or name.endswith("cyclonedx.json"):
        return LockFormat.CYCLONEDX

    if text is not None:
        body = text
    elif p.is_file():
        body = p.read_text(encoding="utf-8")
    else:
        body = ""
    stripped = body.lstrip("\ufeff \t\r\n")
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except (json.JSONDecodeError, OSError, UnicodeError):
            data = None
        if isinstance(data, dict) and data.get("bomFormat") == "CycloneDX":
            return LockFormat.CYCLONEDX
    if "[[packages]]" in body and _line_key(body, "lock-version"):
        return LockFormat.PYLOCK
    if (
        "[[package]]" in body
        and "[[packages]]" not in body
        and (
            _line_key(body, "revision")
            or re.search(
                r"(?m)^source\s*=\s*\{\s*(registry|virtual|editable|git|path|directory)\b",
                body,
            )
        )
    ):
        return LockFormat.UV_LOCK
    return LockFormat.UNKNOWN


def pypi_pins_from_cyclonedx(doc: dict[str, Any]) -> dict[str, str]:
    """Extract ``{normalized_name: version}`` for PyPI components only."""
    pins: dict[str, str] = {}
    for comp in _as_list(doc, "components"):
        if not isinstance(comp, dict):
            continue
        purl = comp.get("purl") or ""
        if isinstance(purl, str) and purl:
            parsed = _pin_from_purl(purl)
            if parsed is not None:
                name, version = parsed
                _store_pin(pins, name, version)
                continue
            lowered = purl.lower()
            if lowered.startswith("pkg:") and not lowered.startswith("pkg:pypi/"):
                continue

        bom_ref = comp.get("bom-ref") or ""
        if isinstance(bom_ref, str) and bom_ref.lower().startswith("pkg:pypi/"):
            parsed = _pin_from_purl(bom_ref)
            if parsed is not None:
                name, version = parsed
                _store_pin(pins, name, version)
                continue

        raw_type = comp.get("type")
        ctype = raw_type.lower() if isinstance(raw_type, str) else ""
        name = comp.get("name")
        version = comp.get("version")
        if ctype not in {"pypi", "library"}:
            continue
        if ctype == "library":
            props = comp.get("properties") or []
            marked_pypi = False
            if isinstance(props, list):
                for prop in props:
                    if not isinstance(prop, dict):
                        continue
                    if prop.get("name") in {
                        "pypi:package",
                        "rgpycrumbs:ecosystem",
                    } and str(prop.get("value", "")).lower() in {
                        "1",
                        "true",
                        "pypi",
                        "python",
                    }:
                        marked_pypi = True
                        break
            if not marked_pypi:
                continue
        if name in (None, "") or version in (None, ""):
            continue
        _store_pin(pins, name, version)

    return pins


def pypi_pins_from_pylock(doc: dict[str, Any]) -> dict[str, str]:
    """Extract pins from a PEP 751 pylock.toml document.

    Uses ``[[packages]]`` entries with ``name`` + ``version``. Packages without
    a version are skipped. VCS, directory, archive, and non-PyPI file URLs are
    skipped. Different versions for one normalized name raise ValueError.
    """
    pins: dict[str, str] = {}
    for pkg in _as_list(doc, "packages"):
        if not isinstance(pkg, dict) or not _pylock_index_pkg(pkg):
            continue
        name = pkg.get("name")
        version = pkg.get("version")
        if name in (None, "") or version in (None, ""):
            continue
        _store_pin(pins, name, version)
    return pins


def pypi_pins_from_uv_lock(doc: dict[str, Any]) -> dict[str, str]:
    """Extract public-PyPI registry pins from a uv.lock document."""
    pins: dict[str, str] = {}
    for pkg in _as_list(doc, "package"):
        if not isinstance(pkg, dict) or not _uv_index_pkg(pkg):
            continue
        name = pkg.get("name")
        version = pkg.get("version")
        if name in (None, "") or version in (None, ""):
            continue
        _store_pin(pins, name, version)
    return pins


def load_cyclonedx(path: str | Path, text: str | None = None) -> dict[str, Any]:
    """Load and validate a CycloneDX JSON document from *path*."""
    p = Path(path)
    if text is None:
        if not p.is_file():
            msg = f"Lock/SBOM path does not exist or is not a file: {p}"
            raise FileNotFoundError(msg)
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeError as exc:
            msg = f"Lock/SBOM is not valid UTF-8: {p}: {exc}"
            raise ValueError(msg) from exc
    try:
        data = json.loads(text.lstrip("\ufeff"))
    except json.JSONDecodeError as exc:
        msg = f"Lock/SBOM is not valid JSON: {p}: {exc}"
        raise ValueError(msg) from exc
    if not isinstance(data, dict):
        msg = f"Lock/SBOM root must be a JSON object: {p}"
        raise ValueError(msg)
    bom_format = data.get("bomFormat")
    if bom_format != "CycloneDX":
        msg = f"Unsupported bomFormat {bom_format!r} (expected CycloneDX): {p}"
        raise ValueError(msg)
    return data


def load_toml_lock(path: str | Path, text: str | None = None) -> dict[str, Any]:
    """Load a TOML lock document (pylock or uv.lock)."""
    p = Path(path)
    if text is None:
        if not p.is_file():
            msg = f"Lock path does not exist or is not a file: {p}"
            raise FileNotFoundError(msg)
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeError as exc:
            msg = f"Lock file is not valid UTF-8: {p}: {exc}"
            raise ValueError(msg) from exc
    toml = _require_tomllib()
    try:
        data = toml.loads(text.lstrip("\ufeff"))
    except ValueError as exc:
        msg = f"Lock file is not valid TOML: {p}: {exc}"
        raise ValueError(msg) from exc
    if not isinstance(data, dict):
        msg = f"Lock root must be a TOML table: {p}"
        raise ValueError(msg)
    return data


def load_pypi_pins(path: str | Path) -> dict[str, str]:
    """Load any supported lock/SBOM path and return a PyPI pin map.

    Raises:
        FileNotFoundError: path missing
        ValueError: unreadable text, unrecognized format, or inconsistent pins
    """
    p = Path(path)
    if not p.is_file():
        msg = f"Lock/SBOM path does not exist or is not a file: {p}"
        raise FileNotFoundError(msg)

    text = p.read_text(encoding="utf-8")
    fmt = detect_lock_format(p, text)

    if fmt is LockFormat.CYCLONEDX:
        return pypi_pins_from_cyclonedx(load_cyclonedx(p, text))

    if fmt is LockFormat.PYLOCK:
        doc = load_toml_lock(p, text)
        if "lock-version" not in doc:
            msg = f"Not a PEP 751 pylock document (missing lock-version): {p}"
            raise ValueError(msg)
        return pypi_pins_from_pylock(doc)

    if fmt is LockFormat.UV_LOCK:
        doc = load_toml_lock(p, text)
        if not _uv_doc(doc):
            msg = f"Not a uv.lock document (missing revision or uv source): {p}"
            raise ValueError(msg)
        return pypi_pins_from_uv_lock(doc)

    msg = (
        f"Unrecognized lock/SBOM format for {p}. "
        "Supported: uv.lock, pylock.toml / pylock.*.toml, CycloneDX JSON."
    )
    raise ValueError(msg)


def pins_to_constraint_lines(pins: dict[str, str]) -> list[str]:
    """Render pin map as pip/uv constraint lines (``name==version``)."""
    safe = checked_pins(pins)
    return [f"{name}=={safe[name]}" for name in sorted(safe)]


def apply_pin_to_spec(pip_spec: str, pins: dict[str, str]) -> str:
    """Pin an index requirement, preserving extras, markers and explicit URLs."""
    if not pins:
        return pip_spec
    safe = checked_pins(pins)
    requirement = Requirement(pip_spec)
    key = normalize_pypi_name(requirement.name)
    if requirement.url or key not in safe:
        return pip_spec
    version = safe[key]
    try:
        fits = requirement.specifier.contains(version, prereleases=True)
    except ValueError as exc:
        msg = f"unsafe package pin {requirement.name!r}=={version!r}"
        raise ValueError(msg) from exc
    if not fits:
        msg = f"Lock pin {requirement.name}=={version} conflicts with {pip_spec}"
        raise ValueError(msg)
    requirement.specifier = SpecifierSet(f"=={version}")
    return str(requirement)


def _no_dup_pairs(pairs: list[tuple[Any, Any]]) -> dict[Any, Any]:
    out: dict[Any, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate lock pin key {key!r}")
        out[key] = value
    return out


def pins_from_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Read pin map from ``RGPKGS_LOCK_PINS`` / legacy pin envs.

    Unset variables yield an empty map. Invalid JSON, non-objects, non-string
    entries, duplicate keys, and conflicting names raise ValueError.
    """
    import os

    environ = env if env is not None else os.environ

    def _raw(key: str) -> str:
        if key not in environ:
            return ""
        value = environ[key]
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError(f"{key} must be a string")
        return value.strip()

    raw = _raw(PINS_ENV) or _raw(PINS_ENV_LEGACY) or _raw(SBOM_PINS_ENV)
    if not raw:
        return {}
    try:
        data = json.loads(raw, object_pairs_hook=_no_dup_pairs)
    except json.JSONDecodeError as exc:
        msg = f"Invalid lock pin JSON in {PINS_ENV}: {exc}"
        raise ValueError(msg) from exc
    if not isinstance(data, dict):
        msg = f"Invalid lock pin JSON in {PINS_ENV}: expected an object"
        raise ValueError(msg)
    items: dict[str, str] = {}
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, str):
            msg = f"Invalid lock pin entry {key!r}: {value!r}"
            raise ValueError(msg)
        items[key] = value
    return checked_pins(items)
