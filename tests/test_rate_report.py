"""The rate-report command summarises a report of spectral-instanton."""

import json

import pytest

pytest.importorskip("chemparseplot.parse.spectral_rate")

from click.testing import CliRunner

from rgpycrumbs.instanton.rate_report import main
from tests._spectral_rate import ROW, document


def _report(tmp_path, *rows):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(document(*rows)), encoding="utf-8")
    return path


def _refused(kelvin):
    return ROW | {
        "temperature_k": kelvin,
        "status": "refused",
        "ln_kappa": None,
        "formula": None,
        "recommended": None,
        "stopping_bar": dict.fromkeys(ROW["stopping_bar"]),
        "refusal": {"kind": "orbit", "reason": "the orbit did not converge"},
    }


def test_every_temperature_has_its_rate_and_the_part_that_limits_it(tmp_path):
    result = CliRunner().invoke(main, [str(_report(tmp_path, ROW, _refused(100.0)))])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    assert summary["system"] == "symmetric Eckart toy"
    assert summary["crossover_temperature_K"] == 300.0
    assert (summary["temperatures"], summary["refused"]) == (2, 1)
    assert summary["forces"] == 2 * 1393
    assert summary["hessian_vector_products"] == 2 * 3869
    rated, refused = summary["rows"]
    assert rated["temperature_K"] == 150.0
    assert rated["ln_kappa"] == 8.161391858098671
    assert rated["bar"] == 8.018946192597123e-8
    assert (rated["largest_bar_part"], rated["largest_bar_share"]) == ("orbit", 5e-8)
    assert rated["recommended_formula"] == "plain"
    assert rated["refusal"] is None
    assert refused["ln_kappa"] is None
    assert refused["largest_bar_part"] is None
    assert refused["refusal"] == "orbit: the orbit did not converge"
    assert refused["forces"] == 1393


def test_a_report_of_another_schema_ends_with_a_message(tmp_path):
    path = _report(tmp_path, ROW)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["schema_version"] = 2
    path.write_text(json.dumps(document), encoding="utf-8")
    result = CliRunner().invoke(main, [str(path)])
    assert result.exit_code == 1
    assert "schema 2" in result.output


def test_the_figure_is_written(tmp_path):
    pytest.importorskip("matplotlib")
    figure = tmp_path / "rate.pdf"
    report = _report(tmp_path, ROW, ROW | {"temperature_k": 100.0})
    result = CliRunner().invoke(main, [str(report), "--plot", str(figure)])
    assert result.exit_code == 0, result.output
    assert figure.read_bytes().startswith(b"%PDF")
