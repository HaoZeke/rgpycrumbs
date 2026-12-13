# SPDX-License-Identifier: MIT
"""Citation notes trace the operations that ran in this process."""

import io
import tomllib
from pathlib import Path

import numpy as np
import pytest

import rgpycrumbs
from rgpycrumbs import _citations as registry
from rgpycrumbs.surfaces.inverse_distance import InverseDistanceSurface

pytestmark = pytest.mark.pure
PAPER = "10.1145/800186.810616"
SOFTWARE = "10.5281/zenodo.18529798"


@pytest.fixture(autouse=True)
def _separate_invocations(monkeypatch):
    for name in ("NO_CITE", "RG_NO_CITE", registry.ENV_DISABLE, "PYTEST_CURRENT_TEST"):
        monkeypatch.delenv(name, raising=False)
    previous = registry.get_citations(include_always=False)
    registry.reset_citations()
    yield
    registry.reset_citations()
    for entry in previous:
        rgpycrumbs.please_cite(entry.key)


def _calculate():
    surface = InverseDistanceSurface([[0, 0], [1, 0]], [1, 2])
    np.testing.assert_allclose(surface([[0.5, 0]]), [1.5])


def test_library_calls_activate_only_the_used_paper(tmp_path, capsys):
    assert not registry.emit_citations(only_if_invoked=True)
    with pytest.raises(KeyError, match="unknown citation key"):
        rgpycrumbs.please_cite("unregistered")
    _calculate()
    _calculate()
    references = registry.get_citations()
    assert [entry.doi for entry in references] == [SOFTWARE, PAPER]
    assert registry.emit_citations(out_dir=tmp_path, only_if_invoked=True)
    captured = capsys.readouterr()
    assert captured.out == ""
    bibliography = (tmp_path / registry.BIBTEX_FILENAME).read_text(encoding="utf-8")
    assert bibliography == rgpycrumbs.citation_bibtex()
    for doi in (SOFTWARE, PAPER):
        assert captured.err.count(doi) == 1
        assert bibliography.count(doi) == 1


@pytest.mark.parametrize(
    "setting", ["NO_CITE", "RG_NO_CITE", registry.ENV_DISABLE, "PYTEST_CURRENT_TEST"]
)
def test_suppression_keeps_explicit_bibtex_available(monkeypatch, tmp_path, setting):
    monkeypatch.setenv(setting, "1")
    _calculate()
    messages = io.StringIO()
    assert not registry.emit_citations(stream=messages, out_dir=tmp_path)
    assert messages.getvalue() == ""
    assert list(tmp_path.iterdir()) == []
    assert PAPER in rgpycrumbs.citation_bibtex()


def test_generator_preserves_trigger_and_complete_bibliography():
    config = Path(__file__).resolve().parents[1] / "citations.toml"
    entries = tomllib.loads(config.read_text(encoding="utf-8"))["entries"]
    assert [e.key for e in registry.ENTRIES] == [e["key"] for e in entries]
    for entry, expected in zip(registry.ENTRIES, entries, strict=True):
        assert vars(entry) == expected
        assert entry.doi in entry.bibtex
        assert entry.trigger
