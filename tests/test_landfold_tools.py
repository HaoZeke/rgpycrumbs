"""The two plane renderers validate the fit and the support distance at the CLI."""

import pytest
from click.testing import CliRunner

from rgpycrumbs.landfold import plot_energy, plot_fes


@pytest.mark.parametrize("command", [plot_energy.main, plot_fes.main])
@pytest.mark.parametrize(
    ("option", "value"), [("--method", "idr"), ("--support-radius", "0")]
)
def test_invalid_fit_is_rejected(command, option, value, tmp_path):
    table = tmp_path / "input.dat"
    table.write_text("0 1 2\n")
    output = tmp_path / "field.png"
    result = CliRunner().invoke(
        command,
        [
            "--input",
            str(table),
            "--output",
            str(output),
            option,
            value,
        ],
    )
    assert result.exit_code == 2, result.output
    assert option in result.output
    assert not output.exists()
