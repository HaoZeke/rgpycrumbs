# SPDX-License-Identifier: MIT
"""Hardware defaults cannot replace a locked native distribution."""

import json

import pytest
from packaging.requirements import Requirement

from rgpycrumbs._aux import _DEPENDENCY_MAP, _resolve_pip_spec
from rgpycrumbs.locks import PINS_ENV

pytestmark = pytest.mark.pure


def test_native_lock_precedes_cpu_fallback(monkeypatch):
    native = Requirement(_DEPENDENCY_MAP["jaxlib"])
    pin = next(s.version for s in native.specifier if s.operator == ">=")
    monkeypatch.setenv(PINS_ENV, json.dumps({native.name: pin}))
    monkeypatch.setattr("rgpycrumbs._aux._has_cuda", lambda: False)
    resolved = Requirement(_resolve_pip_spec("jaxlib"))
    assert resolved.name == native.name
    assert resolved.extras == native.extras
    assert str(resolved.specifier) == f"=={pin}"
