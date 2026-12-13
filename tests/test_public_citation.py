# SPDX-License-Identifier: MIT
"""The public BibTeX entry is available on an ordinary package import."""

import pytest

import rgpycrumbs


@pytest.mark.pure
def test_package_citation_has_software_doi():
    entry = rgpycrumbs.citation_bibtex()
    assert "@software{goswami_rgpycrumbs," in entry
    assert "10.5281/zenodo.18529798" in entry
