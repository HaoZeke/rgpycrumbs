# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""rgconf reads for eOn INI logging, NWChem input, and LI-NEB replay."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_MISSING_NATIVE = "neither rgconf._core nor librgconf_c_abi"


def _native_rgconf():
    rgconf = pytest.importorskip("rgconf")
    try:
        rgconf.catalog()
    except RuntimeError as exc:
        if _MISSING_NATIVE in str(exc):
            pytest.skip(str(exc))
        raise
    return rgconf


def _enum_cases():
    pytest.importorskip("mlflow")
    from rgpycrumbs.eon._mlflow.log_params import _enum_to_ini

    assert _enum_to_ini("saddleSearch") == "saddle_search"
    assert _enum_to_ini("minimization") == "minimization"
    assert _enum_to_ini("processSearch") == "process_search"
    assert _enum_to_ini("akmcProcessSearch") == "akmc"
    assert _enum_to_ini("pointEvaluation") == "point"


def _catalog() -> dict:
    return {
        "params": [
            {
                "key": "runtime.job",
                "kind": "enum",
                "aliases": [
                    {"format": "toml", "section": "run", "key": "job"},
                    {"format": "ini", "section": "Main", "key": "job"},
                ],
            },
            {
                "key": "runtime.temperatureK",
                "kind": "float",
                "aliases": [{"format": "ini", "section": "Main", "key": "temperature"}],
            },
            {"key": "noalias.thing", "kind": "int", "aliases": []},
        ]
    }


def test_enum_tokens_use_eon_ini_spelling():
    _enum_cases()


def test_log_config_ini_rgconf_maps_canonical_keys(tmp_path: Path, monkeypatch):
    pytest.importorskip("mlflow")
    import mlflow

    from rgpycrumbs.eon._mlflow.log_params import log_config_ini

    conf = tmp_path / "config.ini"
    conf.write_text("[Main]\njob = saddle_search\n")
    seen: dict[str, object] = {}
    fake = types.ModuleType("rgconf")

    def catalog():
        return _catalog()

    def resolve_ini_detailed(profile, text, path):
        seen["profile"] = profile
        seen["text"] = text
        seen["path"] = path
        return {
            "profile": profile,
            "fields": {
                "runtime.job": {"value": "saddleSearch", "status": "explicitlySet"},
                "runtime.temperatureK": {"value": 300.0, "status": "profileDefault"},
                "noalias.thing": {"value": 1, "status": "schemaDefault"},
            },
        }

    fake.catalog = catalog
    fake.resolve_ini_detailed = resolve_ini_detailed
    monkeypatch.setitem(sys.modules, "rgconf", fake)

    logged: dict[str, object] = {}
    tags: dict[str, object] = {}
    artifacts: list[object] = []
    monkeypatch.setattr(mlflow, "log_param", logged.__setitem__)
    monkeypatch.setattr(mlflow, "set_tag", tags.__setitem__)
    monkeypatch.setattr(
        mlflow, "log_artifact", lambda *args, **kwargs: artifacts.append(args)
    )

    log_config_ini(conf, w_artifact=False, track_overrides=True)

    assert seen["profile"] == "eonLegacyIni"
    assert seen["path"] == str(conf)
    assert "saddle_search" in str(seen["text"])
    assert logged["Main/job"] == "saddle_search"
    assert logged["Overrides/Main/job"] == "saddle_search"
    assert logged["Main/temperature"] == 300.0
    assert "Overrides/Main/temperature" not in logged
    assert logged["noalias/thing"] == 1
    assert tags["config.hydrate_backend"] == "rgconf"
    assert tags["config.overridden_sections"] == "Main"
    assert artifacts == []


def test_log_config_ini_rgconf_omits_tags_without_a_file(tmp_path: Path, monkeypatch):
    pytest.importorskip("mlflow")
    import mlflow

    from rgpycrumbs.eon._mlflow.log_params import log_config_ini

    fake = types.ModuleType("rgconf")
    fake.catalog = _catalog

    def resolve_ini_detailed(profile, text, path):
        assert profile == "eonLegacyIni"
        assert text == ""
        assert path == "<defaults>"
        return {"runtime.job": {"value": "minimization", "status": "profileDefault"}}

    fake.resolve_ini_detailed = resolve_ini_detailed
    monkeypatch.setitem(sys.modules, "rgconf", fake)

    logged: dict[str, object] = {}
    tags: dict[str, object] = {}
    artifacts: list[object] = []
    monkeypatch.setattr(mlflow, "log_param", logged.__setitem__)
    monkeypatch.setattr(mlflow, "set_tag", tags.__setitem__)
    monkeypatch.setattr(
        mlflow, "log_artifact", lambda *args, **kwargs: artifacts.append(args)
    )

    log_config_ini(tmp_path / "missing.ini", w_artifact=True, track_overrides=True)
    assert logged["Main/job"] == "minimization"
    assert "Overrides/Main/job" not in logged
    assert "config.hydrate_backend" not in tags
    assert artifacts == []


def test_log_config_ini_real_rgconf_logs_main_job(tmp_path: Path, monkeypatch):
    _native_rgconf()
    pytest.importorskip("mlflow")
    import mlflow

    from rgpycrumbs.eon._mlflow.log_params import log_config_ini

    conf = tmp_path / "config.ini"
    conf.write_text("[Main]\njob = process_search\n")
    logged: dict[str, object] = {}
    tags: dict[str, object] = {}
    monkeypatch.setattr(mlflow, "log_param", logged.__setitem__)
    monkeypatch.setattr(mlflow, "set_tag", tags.__setitem__)
    monkeypatch.setattr(mlflow, "log_artifact", lambda *_args, **_kwargs: None)

    log_config_ini(conf, w_artifact=False, track_overrides=True)
    assert logged.get("Main/job") == "process_search"
    assert logged.get("Overrides/Main/job") == "process_search"
    assert tags.get("config.hydrate_backend") == "rgconf"
    assert any(key.startswith("Main/") for key in logged)


def _patch_mlflow(monkeypatch):
    pytest.importorskip("mlflow")
    import mlflow

    logged: dict[str, object] = {}
    monkeypatch.setattr(mlflow, "log_param", logged.__setitem__)
    monkeypatch.setattr(mlflow, "set_tag", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(mlflow, "log_artifact", lambda *_args, **_kwargs: None)
    return logged


def test_log_config_ini_explicit_alias_beats_profile_default(tmp_path: Path, monkeypatch):
    """A later section's explicit value must not be dropped for a shared alias."""
    from rgpycrumbs.eon._mlflow.log_params import log_config_ini

    logged = _patch_mlflow(monkeypatch)
    conf = tmp_path / "config.ini"
    conf.write_text("[Nudged Elastic Band]\nconverged_force = 0.03\nimages = 8\n")
    fake = types.ModuleType("rgconf")

    def catalog():
        return {
            "params": [
                {
                    "key": "optimizer.convergence.forceToleranceEvPerAngstrom",
                    "kind": "float",
                    "aliases": [
                        {
                            "format": "ini",
                            "section": "Optimizer",
                            "key": "converged_force",
                        },
                        {
                            "format": "ini",
                            "section": "Nudged Elastic Band",
                            "key": "converged_force",
                        },
                    ],
                },
                {
                    "key": "band.convergence.forceToleranceEvPerAngstrom",
                    "kind": "float",
                    "aliases": [
                        {
                            "format": "ini",
                            "section": "Optimizer",
                            "key": "converged_force",
                        },
                        {
                            "format": "ini",
                            "section": "Nudged Elastic Band",
                            "key": "converged_force",
                        },
                    ],
                },
                {
                    "key": "band.imageCount",
                    "kind": "uint",
                    "aliases": [
                        {
                            "format": "ini",
                            "section": "Nudged Elastic Band",
                            "key": "images",
                            "transform": "total_from_intermediate_plus_2",
                        }
                    ],
                },
            ]
        }

    def resolve_ini_detailed(_profile, _text, _path):
        return {
            "fields": {
                "optimizer.convergence.forceToleranceEvPerAngstrom": {
                    "value": 0.01,
                    "status": "profileDefault",
                    "via": "profile:eonLegacyIni",
                },
                "band.convergence.forceToleranceEvPerAngstrom": {
                    "value": 0.03,
                    "status": "explicitlySet",
                    "via": "[Nudged Elastic Band] converged_force",
                },
                "band.imageCount": {
                    "value": 10,
                    "status": "userSet",
                    "via": "[Nudged Elastic Band] images",
                },
            }
        }

    fake.catalog = catalog
    fake.resolve_ini_detailed = resolve_ini_detailed
    monkeypatch.setitem(sys.modules, "rgconf", fake)
    log_config_ini(conf, w_artifact=False, track_overrides=True)

    assert logged["Optimizer/converged_force"] == 0.01
    assert "Overrides/Optimizer/converged_force" not in logged
    assert logged["Nudged Elastic Band/converged_force"] == 0.03
    assert logged["Overrides/Nudged Elastic Band/converged_force"] == 0.03
    # Canonical imageCount is intermediates + 2. The INI key stays the file's 8.
    assert logged["Nudged Elastic Band/images"] == 8
    assert logged["Overrides/Nudged Elastic Band/images"] == 8


def test_log_config_ini_same_key_user_beats_derived_and_schema(
    tmp_path: Path, monkeypatch
):
    from rgpycrumbs.eon._mlflow.log_params import log_config_ini

    logged = _patch_mlflow(monkeypatch)
    conf = tmp_path / "config.ini"
    conf.write_text("[Optimizer]\nconverged_force = 0.05\n")
    fake = types.ModuleType("rgconf")

    def _param(key: str) -> dict:
        return {
            "key": key,
            "kind": "float",
            "aliases": [
                {"format": "ini", "section": "Optimizer", "key": "converged_force"}
            ],
        }

    fake.catalog = lambda: {
        "params": [
            _param("band.convergence.forceToleranceEvPerAngstrom"),
            _param("optimizer.convergence.forceToleranceEvPerAngstrom"),
            _param("saddleSearch.convergence.forceToleranceEvPerAngstrom"),
        ]
    }

    def resolve_ini_detailed(_profile, _text, _path):
        return {
            "fields": {
                "band.convergence.forceToleranceEvPerAngstrom": {
                    "value": 0.03,
                    "status": "derivedFromUnset",
                    "via": "derived:optimizer.convergence.forceToleranceEvPerAngstrom",
                },
                "optimizer.convergence.forceToleranceEvPerAngstrom": {
                    "value": 0.05,
                    "status": "explicitlySet",
                    "via": "[Optimizer] converged_force",
                },
                "saddleSearch.convergence.forceToleranceEvPerAngstrom": {
                    "value": 0.01,
                    "status": "schemaDefault",
                    "via": "schema default",
                },
            }
        }

    fake.resolve_ini_detailed = resolve_ini_detailed
    monkeypatch.setitem(sys.modules, "rgconf", fake)
    log_config_ini(conf, w_artifact=False, track_overrides=True)
    assert logged["Optimizer/converged_force"] == 0.05
    assert logged["Overrides/Optimizer/converged_force"] == 0.05


def test_log_config_ini_profile_image_count_stays_canonical(tmp_path: Path, monkeypatch):
    """A profile default was not run through the +2 alias, so it is not unpacked."""
    from rgpycrumbs.eon._mlflow.log_params import log_config_ini

    logged = _patch_mlflow(monkeypatch)
    fake = types.ModuleType("rgconf")
    fake.catalog = lambda: {
        "params": [
            {
                "key": "band.imageCount",
                "kind": "uint",
                "aliases": [
                    {
                        "format": "ini",
                        "section": "Nudged Elastic Band",
                        "key": "images",
                        "transform": "total_from_intermediate_plus_2",
                    }
                ],
            }
        ]
    }

    def resolve_ini_detailed(_profile, text, path):
        assert text == ""
        assert path == "<defaults>"
        return {
            "band.imageCount": {
                "value": 5,
                "status": "profileDefault",
                "via": "profile:eonLegacyIni",
            }
        }

    fake.resolve_ini_detailed = resolve_ini_detailed
    monkeypatch.setitem(sys.modules, "rgconf", fake)
    log_config_ini(tmp_path / "missing.ini", w_artifact=False, track_overrides=True)
    assert logged["Nudged Elastic Band/images"] == 5
    assert "Overrides/Nudged Elastic Band/images" not in logged


def test_log_config_ini_real_rgconf_neb_force_and_images(tmp_path: Path, monkeypatch):
    _native_rgconf()
    from rgpycrumbs.eon._mlflow.log_params import log_config_ini

    logged = _patch_mlflow(monkeypatch)
    conf = tmp_path / "config.ini"
    conf.write_text(
        "\n".join(
            (
                "[Main]",
                "job = saddle_search",
                "[Nudged Elastic Band]",
                "converged_force = 0.03",
                "images = 8",
                "",
            )
        )
    )
    log_config_ini(conf, w_artifact=False, track_overrides=True)
    assert logged["Nudged Elastic Band/converged_force"] == pytest.approx(0.03)
    assert logged["Overrides/Nudged Elastic Band/converged_force"] == pytest.approx(0.03)
    assert logged.get("Optimizer/converged_force") != pytest.approx(0.03)
    assert "Overrides/Optimizer/converged_force" not in logged
    assert logged["Nudged Elastic Band/images"] == 8
    assert logged["Overrides/Nudged Elastic Band/images"] == 8
    assert logged["Main/job"] == "saddle_search"


def _load_nwchem(monkeypatch, rgconf_mod):
    if "pychum" not in sys.modules or not hasattr(sys.modules["pychum"], "render_nwchem"):
        pychum = types.ModuleType("pychum")
        pychum.render_nwchem = lambda **_kwargs: ""
        monkeypatch.setitem(sys.modules, "pychum", pychum)
    monkeypatch.setitem(sys.modules, "rgconf", rgconf_mod)
    sys.modules.pop("rgpycrumbs.eon.generate_nwchem_input", None)
    import rgpycrumbs.eon.generate_nwchem_input as gen

    return gen


def _invoke_nwchem(gen, tmp_path: Path, body: str, captured: dict):
    from click.testing import CliRunner

    def render_nwchem(**kwargs):
        captured.update(kwargs)
        return "start\n"

    gen.render_nwchem = render_nwchem
    pos = tmp_path / "pos.con"
    pos.write_text("dummy")
    conf = tmp_path / "config.ini"
    conf.write_text(body)
    out = tmp_path / "nwchem.nwi"
    result = CliRunner().invoke(
        gen.main,
        ["--pos-file", str(pos), "--config", str(conf), "--output", str(out)],
    )
    assert result.exit_code == 0, result.output
    assert out.read_text() == "start\n"
    return captured


def test_generate_nwchem_reads_contract_slots(tmp_path: Path, monkeypatch):
    fake = types.ModuleType("rgconf")

    def resolve_ini_detailed(profile, text, path):
        assert profile == "eonLegacyIni"
        assert "mem_in_gb" in text
        assert path == str(tmp_path / "config.ini")
        return {
            "eon.socketNwchem.nwchemSettings": {
                "value": "theory.nwi",
                "status": "explicitlySet",
            },
            "eon.socketNwchem.memInGb": {"value": 4, "status": "explicitlySet"},
            "eon.socketNwchem.unixSocketMode": {
                "value": False,
                "status": "explicitlySet",
            },
            "eon.socketNwchem.unixSocket": {"value": "", "status": "schemaDefault"},
            "eon.socketNwchem.host": {"value": "10.1.2.3", "status": "explicitlySet"},
            "eon.socketNwchem.port": {"value": 4242, "status": "explicitlySet"},
        }

    fake.resolve_ini_detailed = resolve_ini_detailed
    try:
        gen = _load_nwchem(monkeypatch, fake)
        captured: dict = {}
        _invoke_nwchem(
            gen,
            tmp_path,
            "[SocketNWChemPot]\nmem_in_gb = 4\nhost = 10.1.2.3\nport = 4242\n",
            captured,
        )
        assert captured["settings_path"] == Path("theory.nwi")
        assert captured["mem_in_gb"] == 4
        assert captured["unix_mode"] is False
        assert captured["socket_address"] == "10.1.2.3:4242"
    finally:
        sys.modules.pop("rgpycrumbs.eon.generate_nwchem_input", None)


def test_generate_nwchem_fallbacks_and_legacy_prefix(tmp_path: Path, monkeypatch):
    fake = types.ModuleType("rgconf")

    def resolve_ini_detailed(profile, _text, _path):
        assert profile == "eonLegacyIni"
        return {
            "profile": "eonLegacyIni",
            "fields": {
                "eonLegacy.socketNwchem.nwchemSettings": {
                    "value": "",
                    "status": "defaultValue",
                },
                "eonLegacy.socketNwchem.memInGb": {
                    "value": 0.0,
                    "status": "defaultValue",
                },
                "eonLegacy.socketNwchem.unixSocketMode": {
                    "value": True,
                    "status": "explicitlySet",
                },
                "eonLegacy.socketNwchem.unixSocket": {
                    "value": "eon_sock",
                    "status": "deprecatedAlias",
                },
                "eonLegacy.socketNwchem.host": {
                    "value": "localhost",
                    "status": "defaultValue",
                },
                "eonLegacy.socketNwchem.port": {"value": 9999, "status": "defaultValue"},
            },
        }

    fake.resolve_ini_detailed = resolve_ini_detailed
    try:
        gen = _load_nwchem(monkeypatch, fake)
        captured: dict = {}
        _invoke_nwchem(gen, tmp_path, "[Main]\njob = minimization\n", captured)
        assert captured["settings_path"] == Path("nwchem_settings.nwi")
        assert captured["mem_in_gb"] == 2
        assert captured["unix_mode"] is True
        assert captured["socket_address"] == "eon_sock"
    finally:
        sys.modules.pop("rgpycrumbs.eon.generate_nwchem_input", None)


def test_generate_nwchem_status_and_whole_numbers(monkeypatch):
    fake = types.ModuleType("rgconf")
    fake.resolve_ini_detailed = lambda *_args, **_kwargs: {}
    try:
        gen = _load_nwchem(monkeypatch, fake)
        key = "eon.socketNwchem.memInGb"
        legacy = "eonLegacy.socketNwchem.memInGb"
        assert gen._int({legacy: {"value": 4.0, "status": "userSet"}}, key, 2) == 4
        assert (
            gen._int({legacy: {"value": "4.0", "status": "explicitlySet"}}, key, 2) == 4
        )
        for status in (
            "profileDefault",
            "schemaDefault",
            "defaultValue",
            "derived",
            "derivedFromUnset",
        ):
            assert gen._int({legacy: {"value": 0.0, "status": status}}, key, 2) == 2
        with pytest.raises(ValueError, match="invalid integer"):
            gen._int({legacy: {"value": 1.5, "status": "explicitlySet"}}, key, 2)
        port = "eon.socketNwchem.port"
        assert (
            gen._int(
                {
                    "eonLegacy.socketNwchem.port": {
                        "value": 4242.0,
                        "status": "layeredOverride",
                    }
                },
                port,
                9999,
            )
            == 4242
        )
    finally:
        sys.modules.pop("rgpycrumbs.eon.generate_nwchem_input", None)


def test_generate_nwchem_rejects_fractional_memory(tmp_path: Path, monkeypatch):
    from click.testing import CliRunner

    fake = types.ModuleType("rgconf")

    def resolve_ini_detailed(_profile, _text, _path):
        return {
            "eonLegacy.socketNwchem.memInGb": {"value": 1.5, "status": "explicitlySet"},
        }

    fake.resolve_ini_detailed = resolve_ini_detailed
    try:
        gen = _load_nwchem(monkeypatch, fake)
        pos = tmp_path / "pos.con"
        pos.write_text("dummy")
        conf = tmp_path / "config.ini"
        conf.write_text("[SocketNWChemPot]\nmem_in_gb = 1.5\n")
        out = tmp_path / "nwchem.nwi"
        result = CliRunner().invoke(
            gen.main,
            ["--pos-file", str(pos), "--config", str(conf), "--output", str(out)],
        )
        assert result.exit_code == 1
        assert not out.exists()
    finally:
        sys.modules.pop("rgpycrumbs.eon.generate_nwchem_input", None)


def test_generate_nwchem_real_rgconf_socket_section(tmp_path: Path, monkeypatch):
    _native_rgconf()
    if "pychum" not in sys.modules or not hasattr(sys.modules["pychum"], "render_nwchem"):
        pychum = types.ModuleType("pychum")
        pychum.render_nwchem = lambda **_kwargs: ""
        monkeypatch.setitem(sys.modules, "pychum", pychum)
    sys.modules.pop("rgpycrumbs.eon.generate_nwchem_input", None)
    try:
        import rgpycrumbs.eon.generate_nwchem_input as gen

        captured: dict = {}
        _invoke_nwchem(
            gen,
            tmp_path,
            "\n".join(
                (
                    "[SocketNWChemPot]",
                    "nwchem_settings = settings.nwi",
                    "mem_in_gb = 4",
                    "unix_socket_mode = false",
                    "host = 10.9.8.7",
                    "port = 4242",
                    "",
                )
            ),
            captured,
        )
        assert captured["mem_in_gb"] == 4
        assert captured["unix_mode"] is False
        assert captured["socket_address"] == "10.9.8.7:4242"
        assert captured["settings_path"] == Path("settings.nwi")
    finally:
        sys.modules.pop("rgpycrumbs.eon.generate_nwchem_input", None)


def test_lineb_physical_config_drops_result_cache(tmp_path: Path, monkeypatch):
    pytest.importorskip("rgconf")
    import rgconf

    from rgpycrumbs.eon.lineb_replay import _physical_config, _read_config

    def resolve_lineb_ini_fields(_profile, text, _path):
        mode = "read" if "result_cache = read" in text else "write"
        return {
            "lineb.initialPath": "seed.con",
            "lineb.resultCache": mode,
            "lineb.images": 3,
        }

    monkeypatch.setattr(rgconf, "resolve_lineb_ini_fields", resolve_lineb_ini_fields)
    cold = tmp_path / "cold"
    warm = tmp_path / "warm"
    cold.mkdir()
    warm.mkdir()
    (cold / "config.ini").write_text(
        "[Lineb]\ninitial_path = seed.con\nresult_cache = write\nimages = 3\n"
    )
    (warm / "config.ini").write_text(
        "[Lineb]\ninitial_path = seed.con\nresult_cache = read\nimages = 3\n"
    )
    assert _physical_config(_read_config(cold)) == _physical_config(_read_config(warm))
    assert _read_config(cold)["lineb.resultCache"] == "write"
    assert _read_config(warm)["lineb.resultCache"] == "read"


def test_lineb_physical_mismatch_raises(tmp_path: Path, monkeypatch):
    pytest.importorskip("rgconf")
    pytest.importorskip("readcon")
    import rgconf

    from rgpycrumbs.eon.lineb_replay import compare

    def resolve_lineb_ini_fields(_profile, text, _path):
        images = 4 if "images = 4" in text else 3
        return {
            "lineb.initialPath": "seed.con",
            "lineb.resultCache": "read",
            "lineb.images": images,
        }

    monkeypatch.setattr(rgconf, "resolve_lineb_ini_fields", resolve_lineb_ini_fields)
    cold = tmp_path / "cold"
    warm = tmp_path / "warm"
    cold.mkdir()
    warm.mkdir()
    (cold / "config.ini").write_text("[Lineb]\ninitial_path = seed.con\nimages = 3\n")
    (warm / "config.ini").write_text("[Lineb]\ninitial_path = seed.con\nimages = 4\n")
    with pytest.raises(ValueError, match="physical configuration differs"):
        compare(cold, warm, False)


def test_initial_path_resolves_against_the_run_directory(tmp_path: Path):
    from rgpycrumbs.eon.lineb_replay import _initial_path_file

    assert _initial_path_file(tmp_path, {"lineb.initialPath": "seed.con"}) == (
        tmp_path / "seed.con"
    )
    assert _initial_path_file(tmp_path, {"lineb.initialPath": "/tmp/band.con"}) == Path(
        "/tmp/band.con"
    )
    with pytest.raises(KeyError, match="initial_path"):
        _initial_path_file(tmp_path, {"lineb.initialPath": ""})


def test_lineb_real_rgconf_ignores_result_cache_only(tmp_path: Path):
    _native_rgconf()
    from rgpycrumbs.eon.lineb_replay import _physical_config, _read_config

    cold = tmp_path / "cold"
    warm = tmp_path / "warm"
    cold.mkdir()
    warm.mkdir()
    (cold / "config.ini").write_text(
        "[Lineb]\ninitial_path = seed.con\nresult_cache = write\n"
    )
    (warm / "config.ini").write_text(
        "[Lineb]\ninitial_path = seed.con\nresult_cache = read\n"
    )
    cold_cfg = _read_config(cold)
    warm_cfg = _read_config(warm)
    assert cold_cfg["lineb.initialPath"] == "seed.con"
    assert cold_cfg["lineb.resultCache"] != warm_cfg["lineb.resultCache"]
    assert _physical_config(cold_cfg) == _physical_config(warm_cfg)
