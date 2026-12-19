#!/usr/bin/env python3
"""Generate NWChem input files from eOn configuration and structures.

.. versionadded:: 0.0.2
"""

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "ase>=3.25",
#   "click>=8.2.1",
#   "rich",
#   "pychum",
#   "rgpycrumbs>=1.10.2",
#   "rgconf>=0.6.0",
# ]
# ///

import logging
import sys
from pathlib import Path

import click
from pychum import render_nwchem
from rich.logging import RichHandler

# --- Logging Configuration ---
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)],
)

# User-written values. Schema and profile defaults keep the script fallbacks.
# rgconf 0.6.0 reports explicitlySet / layeredOverride / mutatedMidRun /
# deprecatedAlias. userSet is the same class if a caller renames it.
# profileDefault, defaultValue, schemaDefault, derived, and derivedFromUnset
# are not assignments.
_SET_STATUSES = frozenset(
    {
        "explicitlySet",
        "layeredOverride",
        "mutatedMidRun",
        "deprecatedAlias",
        "userSet",
    }
)
_MISSING = object()


def _detailed_slots(payload: dict) -> dict:
    """Return canonical-key slots from a flat map or a profile/fields envelope."""
    fields = payload.get("fields")
    if isinstance(fields, dict) and "value" not in payload:
        sample = next(iter(fields.values()), None)
        if sample is None or (isinstance(sample, dict) and "value" in sample):
            return fields
    return payload


def _slot(slots: dict, canonical: str) -> dict | None:
    keys = [canonical]
    if canonical.startswith("eon."):
        keys.append("eonLegacy." + canonical[len("eon.") :])
    for key in keys:
        slot = slots.get(key)
        if isinstance(slot, dict) and "value" in slot:
            return slot
    return None


def _assigned(slots: dict, canonical: str):
    slot = _slot(slots, canonical)
    if slot is None or slot.get("status") not in _SET_STATUSES:
        return _MISSING
    return slot.get("value")


def _text(slots: dict, canonical: str, fallback: str) -> str:
    value = _assigned(slots, canonical)
    if value is _MISSING or value is None:
        return fallback
    text = str(value).strip()
    return text or fallback


def _whole_int(value: object, canonical: str) -> int:
    """Parse an integer. A fractional Float64 is an error, not a truncation."""
    if isinstance(value, bool) or value == "":
        raise ValueError(f"invalid integer for {canonical}: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        number = value
    else:
        try:
            number = float(str(value).strip())
        except ValueError as exc:
            raise ValueError(f"invalid integer for {canonical}: {value!r}") from exc
    try:
        whole = int(number)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"invalid integer for {canonical}: {value!r}") from exc
    if number != whole:
        raise ValueError(f"invalid integer for {canonical}: {value!r}")
    return whole


def _int(slots: dict, canonical: str, fallback: int) -> int:
    value = _assigned(slots, canonical)
    if value is _MISSING or value is None:
        return fallback
    return _whole_int(value, canonical)


def _bool(slots: dict, canonical: str, fallback: bool) -> bool:
    value = _assigned(slots, canonical)
    if value is _MISSING or value is None:
        return fallback
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "yes", "true", "on"}:
        return True
    if text in {"0", "no", "false", "off"}:
        return False
    raise ValueError(f"Not a boolean: {value!r}")


def _import_rgconf():
    """Import rgconf via ensure_import (uv / AUTO_DEPS), or directly in uv --script runs."""
    try:
        from rgpycrumbs._aux import ensure_import  # noqa: PLC0415
    except ImportError:
        import rgconf  # noqa: PLC0415

        return rgconf
    return ensure_import("rgconf")


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--pos-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("pos.con"),
    show_default=True,
    help="Path to the input geometry file (e.g., in eOn .con format).",
)
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("config.ini"),
    show_default=True,
    help="Path to the eonclient config.ini file to read settings from.",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    default=Path("nwchem_socket.nwi"),
    show_default=True,
    help="Name of the final NWChem input file to be generated.",
)
def main(pos_file: Path, config: Path, output: Path):
    """Generate an NWChem input file for use with the eOn SocketNWChemPot."""
    logging.info(f"Reading settings from [cyan]{config}[/cyan]")
    try:
        # Same defaults as the C++ socket options when the INI leaves them unset.
        rgconf = _import_rgconf()
        slots = _detailed_slots(
            rgconf.resolve_ini_detailed(
                "eonLegacyIni",
                config.read_text(encoding="utf-8"),
                str(config),
            )
        )
        settings_path = Path(
            _text(slots, "eon.socketNwchem.nwchemSettings", "nwchem_settings.nwi")
        )
        logging.info(f"Using NWChem settings file: [yellow]{settings_path}[/yellow]")

        mem_in_gb = _int(slots, "eon.socketNwchem.memInGb", 2)
        logging.info(f"Setting memory to: [yellow]{mem_in_gb} GB[/yellow]")

        is_unix_mode = _bool(slots, "eon.socketNwchem.unixSocketMode", False)

        if is_unix_mode:
            socket_address = _text(slots, "eon.socketNwchem.unixSocket", "eon_nwchem")
            logging.info(
                f"Mode: [yellow]UNIX[/yellow], Socket Name: [yellow]{socket_address}[/yellow]"
            )
        else:
            host = _text(slots, "eon.socketNwchem.host", "127.0.0.1")
            port = _int(slots, "eon.socketNwchem.port", 9999)
            socket_address = f"{host}:{port}"
            logging.info(
                f"Mode: [yellow]TCP/IP[/yellow], Address: [yellow]{socket_address}[/yellow]"
            )

        rendered_output = render_nwchem(
            pos_file=pos_file,
            settings_path=settings_path,
            socket_address=socket_address,
            unix_mode=is_unix_mode,
            mem_in_gb=mem_in_gb,
        )

        with open(output, "w") as f:
            f.write(rendered_output)

        logging.info("[bold green]Success![/bold green] NWChem input file generated.")

    except Exception as e:
        logging.critical(f"Error generating NWChem input: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
