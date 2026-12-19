"""Check the release shown in Sphinx, CodeMeta, Zenodo and CITATION.cff."""

import argparse
import json
import re
from datetime import date
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def release_fields(root):
    """The first release heading supplies both the number and the calendar date."""
    notes = (root / "CHANGELOG.rst").read_text(encoding="utf-8")
    match = re.search(
        r"^rgpycrumbs (\d+\.\d+\.\d+) \((\d{4}-\d{2}-\d{2})\)$", notes, re.MULTILINE
    )
    if match is None:
        msg = "Missing dated release heading in CHANGELOG.rst"
        raise ValueError(msg)
    version, published = match.groups()
    return version, date.fromisoformat(published).isoformat()


def updates(root):
    """Prepare every edit before writing. Preserve CFF comments and nested references."""
    version, published = release_fields(root)
    with (root / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    fields = {
        "codemeta.json": {
            "version": version,
            "datePublished": published,
            "softwareRequirements": project["dependencies"],
        },
        ".zenodo.json": {"version": version, "publication_date": published},
    }
    changed = {}
    for name, expected in fields.items():
        path = root / name
        data = json.loads(path.read_text(encoding="utf-8"))
        if any(data.get(key) != value for key, value in expected.items()):
            data.update(expected)
            changed[path] = json.dumps(data, indent=2, ensure_ascii=False) + "\n"

    path = root / "CITATION.cff"
    original = text = path.read_text(encoding="utf-8")
    for key, value in (("version", version), ("date-released", published)):
        text, count = re.subn(
            rf"""^{key}:[ \t]*["']?v?[0-9.-]+["']?(?=[ \t]*(?:#.*)?$)""",
            f'{key}: "{value}"',
            text,
            flags=re.MULTILINE,
        )
        if count != 1:
            msg = f"Expected one top-level {key} in {path.name}"
            raise ValueError(msg)
    if text != original:
        changed[path] = text
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update citation files")
    args = parser.parse_args()
    changes = updates(ROOT)
    if changes and not args.write:
        names = ", ".join(path.name for path in changes)
        msg = (
            f"Stale metadata in {names}. Run uv run --no-project "
            "scripts/sync_release_metadata.py --write"
        )
        raise SystemExit(msg)
    for path, content in changes.items():
        path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
