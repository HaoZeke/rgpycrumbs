import atexit
import os
import sys

from rgpycrumbs._citations import (
    enable_atexit_citations as _enable_atexit_citations,
)
from rgpycrumbs._citations import (
    format_bibtex as citation_bibtex,
)
from rgpycrumbs._citations import (
    please_cite as _please_cite,
)

try:
    from rgpycrumbs._version import __version__
except ImportError:
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("rgpycrumbs")
    except PackageNotFoundError:
        __version__ = "unknown"

__all__ = ["__version__", "citation_bibtex", "please_cite"]


def please_cite(key: str = "rgpycrumbs_software") -> None:
    """Record a method for the citation note and the BibTeX bibliography.

    An empty call records use of the software alone. Repeated calls for the
    same method share one entry. Unknown keys raise KeyError.
    """
    _please_cite(key)



def _write_tool_references(directory: str) -> None:
    """Let the launcher report a successful run, using the worker's own versions."""
    from pathlib import Path

    from rgpycrumbs import _citations

    if _citations.is_suppressed() or not _citations.get_citations(include_always=False):
        return
    root = Path(directory)
    with (root / _citations.BIBTEX_FILENAME).open("x", encoding="utf-8") as bib:
        bib.write(citation_bibtex())
    with (root / "rgpycrumbs.txt").open("x", encoding="utf-8") as note:
        note.write(_citations.format_banner())


_tool_report = os.environ.get("_RG_TOOL_REFERENCES")
if _tool_report:
    atexit.register(_write_tool_references, _tool_report)
elif "pytest" not in sys.modules:
    # pytest clears PYTEST_CURRENT_TEST before interpreter shutdown.
    _enable_atexit_citations()


def __getattr__(name):
    import importlib

    _LAZY = {"surfaces", "basetypes", "interpolation", "geom"}
    if name in _LAZY:
        try:
            return importlib.import_module(f".{name}", __name__)
        except ImportError as exc:
            msg = (
                f"rgpycrumbs.{name} requires optional deps. "
                "Set RGPYCRUMBS_AUTO_DEPS=1 to auto-resolve via uv, "
                "or install the needed packages (e.g. jax, scipy) yourself. "
                "CLI tools use PEP 723 + uv run instead."
            )
            raise ImportError(msg) from exc
    aerr = f"module 'rgpycrumbs' has no attribute {name}"
    raise AttributeError(aerr)
