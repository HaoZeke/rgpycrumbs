# SPDX-License-Identifier: MIT
"""An installed plotting command needs the same extras as its unlocked form."""

import json

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

from rgpycrumbs._aux import (
    _DEPENDENCY_MAP,
    _UNPUBLISHED_GIT,
    _install_spec,
    _resolve_pip_spec,
)
from rgpycrumbs.locks import PINS_ENV, apply_pin_to_spec

pytestmark = pytest.mark.pure


def test_plotting_extras_survive_a_lock(monkeypatch):
    unpinned = Requirement(_DEPENDENCY_MAP["chemparseplot"])
    floor = next(s.version for s in unpinned.specifier if s.operator == ">=")
    monkeypatch.setenv(PINS_ENV, json.dumps({unpinned.name: floor}))
    locked = Requirement(_install_spec(_resolve_pip_spec("chemparseplot.plot.neb")))
    assert locked.name == unpinned.name
    assert locked.extras == unpinned.extras == {"neb", "plot"}
    assert str(locked.specifier) == f"=={floor}"
    assert locked.url is None


def test_lock_preserves_markers_and_refuses_incompatible_versions():
    spec = 'some_pkg[data]>=2; python_version >= "3.10"'
    locked = apply_pin_to_spec(spec, {"some-pkg": "2.3"})
    assert Requirement(locked) == Requirement(spec.replace(">=2", "==2.3"))
    with pytest.raises(ValueError, match="conflicts"):
        apply_pin_to_spec(spec, {"some-pkg": "1.5"})


def test_git_fallback_respects_the_requested_source_and_version():
    version, url = _UNPUBLISHED_GIT["readcon-ops"]
    default = Requirement(_install_spec(_DEPENDENCY_MAP["readcon_ops"]))
    assert default.url == url
    exact = _install_spec(f"readcon_ops=={version}")
    assert Requirement(exact) == default
    different = f"readcon-ops=={Version(version).major + 1}.0"
    assert _install_spec(different) == different
    direct = "readcon-ops @ https://example.org/source.zip"
    assert _install_spec(direct) == direct
    assert apply_pin_to_spec(direct, {"readcon-ops": version}) == direct
