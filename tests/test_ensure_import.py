import importlib
import sys
import types
import warnings
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from rgpycrumbs._aux import (
    _DEPENDENCY_MAP,
    _get_dep_cache_dir,
    _has_cuda,
    _resolve_pip_spec,
    ensure_import,
    lazy_import,
    warn_on_direct_script_import,
)

pytestmark = pytest.mark.pure


# ---------------------------------------------------------------------------
# _has_cuda
# ---------------------------------------------------------------------------
class TestHasCuda:
    def setup_method(self):
        import rgpycrumbs._aux as aux

        aux._cuda_available = None  # reset cache

    def teardown_method(self):
        import rgpycrumbs._aux as aux

        aux._cuda_available = None

    @patch("shutil.which", return_value=None)
    def test_no_nvidia_smi(self, _mock_which):
        assert _has_cuda() is False

    @patch("subprocess.run")
    @patch("shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_nvidia_smi_success(self, _mock_which, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        assert _has_cuda() is True

    @patch("subprocess.run", side_effect=OSError("no device"))
    @patch("shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_nvidia_smi_oserror(self, _mock_which, _mock_run):
        assert _has_cuda() is False

    @patch("shutil.which", return_value=None)
    def test_result_cached(self, mock_which):
        _has_cuda()
        _has_cuda()
        # shutil.which called once; second call uses cache
        mock_which.assert_called_once()


# ---------------------------------------------------------------------------
# _get_dep_cache_dir
# ---------------------------------------------------------------------------
class TestGetDepCacheDir:
    def test_default_path(self, monkeypatch):
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        result = _get_dep_cache_dir()
        assert result.parent == Path.home() / ".cache" / "rgpycrumbs" / "deps"

    def test_xdg_override(self, monkeypatch, tmp_path):
        xdg = str(tmp_path / "xdg")
        monkeypatch.setenv("XDG_CACHE_HOME", xdg)
        result = _get_dep_cache_dir()
        assert result.parent == Path(xdg) / "rgpycrumbs" / "deps"

    def test_directory_is_named_after_the_compiled_modules(self):
        assert EXTENSION_SUFFIXES[0].startswith(f".{_get_dep_cache_dir().name}.")

    @pytest.mark.parametrize(
        ("suffixes", "tag"),
        [
            (
                [".cpython-310-x86_64-linux-gnu.so", ".abi3.so", ".so"],
                "cpython-310-x86_64-linux-gnu",
            ),
            (
                [".cpython-310-aarch64-linux-gnu.so", ".abi3.so", ".so"],
                "cpython-310-aarch64-linux-gnu",
            ),
            ([".cpython-310-darwin.so", ".abi3.so", ".so"], "cpython-310-darwin"),
            ([".cp310-win_amd64.pyd", ".pyd"], "cp310-win_amd64"),
        ],
    )
    def test_other_interpreters_have_their_own_directory(
        self, monkeypatch, suffixes, tag
    ):
        mine = _get_dep_cache_dir()
        monkeypatch.setattr("rgpycrumbs._aux.EXTENSION_SUFFIXES", suffixes)
        other = _get_dep_cache_dir()
        assert other == mine.parent / tag
        # The suite runs on Python 3.10 too, so only the tag can be equal.
        assert (other == mine) == (tag == mine.name)


# ---------------------------------------------------------------------------
# _resolve_pip_spec
# ---------------------------------------------------------------------------
class TestResolvePipSpec:
    def setup_method(self):
        import rgpycrumbs._aux as aux

        aux._cuda_available = None

    def teardown_method(self):
        import rgpycrumbs._aux as aux

        aux._cuda_available = None

    @patch("rgpycrumbs._aux._has_cuda", return_value=False)
    def test_jax_cpu_override(self, _mock_cuda):
        spec = _resolve_pip_spec("jax")
        assert "cpu" in spec

    @patch("rgpycrumbs._aux._has_cuda", return_value=True)
    def test_jax_cuda_no_override(self, _mock_cuda):
        spec = _resolve_pip_spec("jax")
        assert spec == "jax>=0.4"

    @patch("rgpycrumbs._aux._has_cuda", return_value=False)
    def test_scipy_no_override(self, _mock_cuda):
        spec = _resolve_pip_spec("scipy")
        assert spec == "scipy>=1.11"


# ---------------------------------------------------------------------------
# ensure_import
# ---------------------------------------------------------------------------
class TestEnsureImport:
    @patch("importlib.import_module")
    def test_already_available(self, mock_import):
        """Module in current env: no subprocess, no uv."""
        fake_mod = types.ModuleType("jax")
        mock_import.return_value = fake_mod

        result = ensure_import("jax")

        assert result is fake_mod
        mock_import.assert_called_once_with("jax")

    @patch("importlib.import_module")
    def test_from_parent_env(self, mock_import, monkeypatch):
        """Falls back to parent site-packages."""
        parent_path = "/parent/site-packages"
        monkeypatch.setenv("RGPYCRUMBS_PARENT_SITE_PACKAGES", parent_path)
        monkeypatch.setattr(sys, "path", ["/local/lib"])

        fake_mod = types.ModuleType("jax")
        # 1st call (ensure_import step 1) fails
        # 2nd call (step 1 inside _import_from_parent_env) fails
        # 3rd call (step 2 inside _import_from_parent_env with parent path) succeeds
        mock_import.side_effect = [
            ImportError("not here"),
            ImportError("not local"),
            fake_mod,
        ]

        result = ensure_import("jax")
        assert result is fake_mod

    @patch("importlib.import_module")
    def test_from_cache_dir(self, mock_import, monkeypatch, tmp_path):
        """Finds module in uv cache directory."""
        import rgpycrumbs._aux as aux

        monkeypatch.delenv("RGPYCRUMBS_PARENT_SITE_PACKAGES", raising=False)
        monkeypatch.delenv("RGPYCRUMBS_AUTO_DEPS", raising=False)
        monkeypatch.delenv("RGPKGS_AUTO_DEPS", raising=False)
        # Drop any prior real cache entry so only the temp cache is in play.
        monkeypatch.setattr(sys, "path", ["/local/lib"])

        cache_dir = tmp_path / "rgpycrumbs" / "deps"
        cache_dir.mkdir(parents=True)
        monkeypatch.setattr(aux, "_get_dep_cache_dir", lambda: cache_dir)

        fake_mod = types.ModuleType("jax")
        # step 1 fails, _import_from_parent_env returns None (no env var),
        # step 3 (cache) succeeds
        call_count = 0

        def side_effect(_name):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise ImportError("nope")
            return fake_mod

        mock_import.side_effect = side_effect

        result = ensure_import("jax")
        assert result is fake_mod
        assert str(cache_dir) in sys.path

    def test_uv_install_triggered(self, monkeypatch, tmp_path):
        """With RGPYCRUMBS_AUTO_DEPS=1, triggers uv install."""
        monkeypatch.setenv("RGPYCRUMBS_AUTO_DEPS", "1")
        monkeypatch.delenv("RGPKGS_AUTO_DEPS", raising=False)
        monkeypatch.delenv("RGPYCRUMBS_PARENT_SITE_PACKAGES", raising=False)

        cache_dir = tmp_path / "rgpycrumbs" / "deps"
        monkeypatch.setattr("rgpycrumbs._aux._get_dep_cache_dir", lambda: cache_dir)

        uv_called_with = []
        original_import = importlib.import_module

        def mock_uv_install(spec, target):
            uv_called_with.append((spec, target))
            # Simulate uv creating the cache dir and "installing" scipy
            target.mkdir(parents=True, exist_ok=True)

        monkeypatch.setattr("rgpycrumbs._aux._uv_install", mock_uv_install)

        fake_mod = types.ModuleType("scipy")
        installed = False

        def mock_import(name):
            if name == "scipy" and not installed:
                raise ImportError("not installed")
            if name == "scipy" and installed:
                return fake_mod
            return original_import(name)

        # First, the module is missing; after uv_install, it appears.
        # We toggle `installed` once _uv_install has been called.
        def uv_install_and_toggle(spec, target):
            nonlocal installed
            uv_called_with.append((spec, target))
            target.mkdir(parents=True, exist_ok=True)
            installed = True

        monkeypatch.setattr("rgpycrumbs._aux._uv_install", uv_install_and_toggle)
        monkeypatch.setattr(importlib, "import_module", mock_import)

        result = ensure_import("scipy")
        assert result is fake_mod
        assert len(uv_called_with) == 1
        assert "scipy" in uv_called_with[0][0]

    @patch("importlib.import_module")
    def test_no_auto_deps_raises(self, mock_import, monkeypatch):
        """Without RGPYCRUMBS_AUTO_DEPS, raises ImportError with message."""
        monkeypatch.delenv("RGPYCRUMBS_AUTO_DEPS", raising=False)
        monkeypatch.delenv("RGPKGS_AUTO_DEPS", raising=False)
        monkeypatch.delenv("RGPYCRUMBS_PARENT_SITE_PACKAGES", raising=False)
        monkeypatch.setattr(sys, "path", ["/local/lib"])
        mock_import.side_effect = ImportError("nope")

        with pytest.raises(ImportError, match="pip install"):
            ensure_import("jax")

    def test_rgpkgs_auto_deps_triggers_uv_install(self, monkeypatch, tmp_path):
        """Ecosystem RGPKGS_AUTO_DEPS=1 alone enables auto-install (no legacy env)."""
        monkeypatch.delenv("RGPYCRUMBS_AUTO_DEPS", raising=False)
        monkeypatch.delenv("RGPYCRUMBS_PARENT_SITE_PACKAGES", raising=False)
        monkeypatch.setenv("RGPKGS_AUTO_DEPS", "1")

        cache_dir = tmp_path / "rgpycrumbs" / "deps"
        monkeypatch.setattr("rgpycrumbs._aux._get_dep_cache_dir", lambda: cache_dir)

        original_import = importlib.import_module
        uv_called_with = []
        fake_mod = types.ModuleType("scipy")
        installed = False

        def mock_import(name):
            if name == "scipy" and not installed:
                raise ImportError("not installed")
            if name == "scipy" and installed:
                return fake_mod
            return original_import(name)

        def uv_install_and_toggle(spec, target):
            nonlocal installed
            uv_called_with.append((spec, target))
            target.mkdir(parents=True, exist_ok=True)
            installed = True

        monkeypatch.setattr("rgpycrumbs._aux._uv_install", uv_install_and_toggle)
        monkeypatch.setattr(importlib, "import_module", mock_import)

        result = ensure_import("scipy")
        assert result is fake_mod
        assert len(uv_called_with) == 1
        assert "scipy" in uv_called_with[0][0]

    @patch("importlib.import_module")
    def test_unknown_module_message(self, mock_import, monkeypatch):
        """Unknown modules get a conda/pixi suggestion."""
        monkeypatch.delenv("RGPYCRUMBS_AUTO_DEPS", raising=False)
        monkeypatch.delenv("RGPKGS_AUTO_DEPS", raising=False)
        monkeypatch.delenv("RGPYCRUMBS_PARENT_SITE_PACKAGES", raising=False)
        monkeypatch.setattr(sys, "path", ["/local/lib"])
        mock_import.side_effect = ImportError("nope")

        with pytest.raises(ImportError, match="pixi"):
            ensure_import("ira_mod")


# ---------------------------------------------------------------------------
# lazy_import
# ---------------------------------------------------------------------------
class TestLazyModule:
    @patch("rgpycrumbs._aux.ensure_import")
    def test_defers_import(self, mock_ensure):
        """Proxy does not call ensure_import at construction time."""
        proxy = lazy_import("jax")
        mock_ensure.assert_not_called()
        assert "unresolved" in repr(proxy)

    @patch("rgpycrumbs._aux.ensure_import")
    def test_resolves_on_attr(self, mock_ensure):
        """First attribute access triggers ensure_import."""
        fake_mod = types.ModuleType("jax")
        fake_mod.numpy = "jnp"
        mock_ensure.return_value = fake_mod

        proxy = lazy_import("jax")
        result = proxy.numpy

        assert result == "jnp"
        mock_ensure.assert_called_once_with("jax")

    @patch("rgpycrumbs._aux.ensure_import")
    def test_caches_resolution(self, mock_ensure):
        """Subsequent accesses reuse the resolved module."""
        fake_mod = types.ModuleType("jax")
        fake_mod.a = 1
        fake_mod.b = 2
        mock_ensure.return_value = fake_mod

        proxy = lazy_import("jax")
        _ = proxy.a
        _ = proxy.b

        mock_ensure.assert_called_once()


class TestWarnOnDirectScriptImport:
    def test_warns_when_imported_without_dispatch_env(self, monkeypatch):
        monkeypatch.delenv("RGPYCRUMBS_AUTO_DEPS", raising=False)
        monkeypatch.delenv("RGPKGS_AUTO_DEPS", raising=False)
        monkeypatch.delenv("RGPYCRUMBS_PARENT_SITE_PACKAGES", raising=False)
        monkeypatch.delenv("RGPYCRUMBS_SUPPRESS_SCRIPT_IMPORT_WARNING", raising=False)

        with pytest.warns(UserWarning, match="dispatched PEP 723 script"):
            warn_on_direct_script_import(
                "rgpycrumbs.eon.plt_neb", "rgpycrumbs eon plt-neb"
            )

    def test_no_warning_for_main_execution(self, monkeypatch):
        monkeypatch.delenv("RGPYCRUMBS_AUTO_DEPS", raising=False)
        monkeypatch.delenv("RGPKGS_AUTO_DEPS", raising=False)
        monkeypatch.delenv("RGPYCRUMBS_PARENT_SITE_PACKAGES", raising=False)
        monkeypatch.delenv("RGPYCRUMBS_SUPPRESS_SCRIPT_IMPORT_WARNING", raising=False)

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            warn_on_direct_script_import("__main__", "rgpycrumbs eon plt-neb")
        assert not record

    def test_no_warning_when_auto_deps_enabled(self, monkeypatch):
        monkeypatch.setenv("RGPYCRUMBS_AUTO_DEPS", "1")
        monkeypatch.delenv("RGPKGS_AUTO_DEPS", raising=False)
        monkeypatch.delenv("RGPYCRUMBS_PARENT_SITE_PACKAGES", raising=False)
        monkeypatch.delenv("RGPYCRUMBS_SUPPRESS_SCRIPT_IMPORT_WARNING", raising=False)

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            warn_on_direct_script_import(
                "rgpycrumbs.eon.plt_neb", "rgpycrumbs eon plt-neb"
            )
        assert not record

    def test_no_warning_when_rgpkgs_auto_deps_enabled(self, monkeypatch):
        monkeypatch.delenv("RGPYCRUMBS_AUTO_DEPS", raising=False)
        monkeypatch.setenv("RGPKGS_AUTO_DEPS", "1")
        monkeypatch.delenv("RGPYCRUMBS_PARENT_SITE_PACKAGES", raising=False)
        monkeypatch.delenv("RGPYCRUMBS_SUPPRESS_SCRIPT_IMPORT_WARNING", raising=False)

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            warn_on_direct_script_import(
                "rgpycrumbs.eon.plt_neb", "rgpycrumbs eon plt-neb"
            )
        assert not record


# ---------------------------------------------------------------------------
# Dependency map consistency
# ---------------------------------------------------------------------------
class TestDependencyMap:
    def test_map_values_are_pip_specs(self):
        """Map is module → pip spec only (no feature-extra names)."""
        for mod, pip_spec in _DEPENDENCY_MAP.items():
            assert isinstance(pip_spec, str) and pip_spec, f"{mod}: empty/invalid spec"

    def test_map_has_expected_entries(self):
        assert "jax" in _DEPENDENCY_MAP
        assert "scipy" in _DEPENDENCY_MAP
        assert "ase" in _DEPENDENCY_MAP
        assert "adjustText" in _DEPENDENCY_MAP
        # Special-case deps intentionally stay out of the default auto-install map
        assert "ira_mod" not in _DEPENDENCY_MAP
        assert "tblite" not in _DEPENDENCY_MAP
        assert "ovito" not in _DEPENDENCY_MAP

    @pytest.mark.skipif(
        sys.version_info < (3, 11), reason="tomllib requires Python 3.11+"
    )
    def test_no_runtime_feature_extras(self):
        """Feature extras are gone; only dev extras may remain."""
        import tomllib

        pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
        with open(pyproject, "rb") as f:
            data = tomllib.load(f)
        extras = set(data["project"]["optional-dependencies"].keys())
        assert not extras & {"analysis", "surfaces", "interpolation", "all"}
        assert extras <= {"lint", "release", "test", "eon"}


@pytest.mark.parametrize("install", [False, True])
def test_cached_dependencies_preserve_active_metadata(monkeypatch, tmp_path, install):
    """An optional import must not mask the environment's package or version."""
    from importlib.metadata import version

    from rgpycrumbs import _aux

    active = tmp_path / "active"
    cache = tmp_path / "deps"
    name = "plot_dependency_probe"
    monkeypatch.syspath_prepend(str(active))
    monkeypatch.delenv("RGPYCRUMBS_PARENT_SITE_PACKAGES", raising=False)
    monkeypatch.setenv("RGPKGS_AUTO_DEPS", "1" if install else "0")
    monkeypatch.setattr(_aux, "_get_dep_cache_dir", lambda: cache)
    monkeypatch.setitem(_aux._DEPENDENCY_MAP, name, name)

    def package(root, release):
        info = root / f"plot_binding-{release}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Name: plot-binding\nVersion: {release}\n")
        (root / "plot_binding.py").write_text(f"VERSION = {release!r}\n")

    def populate(spec, root):
        assert spec == name
        package(root, "1.0")
        (root / f"{name}.py").write_text("import plot_binding\n")

    package(active, "2.0")
    if install:
        monkeypatch.setattr(_aux, "_uv_install", populate)
    else:
        populate(name, cache)
    try:
        module = _aux.ensure_import(name)
        assert module.plot_binding.VERSION == version("plot-binding") == "2.0"
        assert Path(module.__file__).parent == cache
    finally:
        sys.modules.pop(name, None)
        sys.modules.pop("plot_binding", None)
