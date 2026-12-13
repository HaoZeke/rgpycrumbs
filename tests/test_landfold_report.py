"""Surface command flags are consistent across energy and occupancy fits."""

import json
from types import SimpleNamespace

import click
import numpy as np
import pytest
from click.testing import CliRunner

from rgpycrumbs.landfold._fit import fit_options, fit_report


@pytest.mark.pure
def test_fit_report(tmp_path):
    path = tmp_path / "field.svg"
    surface = SimpleNamespace(method="idw", residuals=np.array([-1.0, 0.5, 0.0]))
    assert json.loads(fit_report(path, surface)) == {
        "figure": str(path),
        "method": "idw",
        "observations": 3,
        "mean_absolute_residual": 0.5,
        "maximum_absolute_residual": 1.0,
    }


@pytest.mark.pure
@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--rbf-smooth", "0"),
        ("--support-radius", "nan"),
        ("--smoothing", "-0.1"),
        ("--smoothing", "inf"),
    ],
)
def test_nonphysical_settings_fail_before_plotting(option, value):
    @click.command()
    @fit_options
    def probe(**options):
        click.echo(options)

    result = CliRunner().invoke(probe, [option, value])
    assert result.exit_code == 2, result.output
    assert option in result.output
