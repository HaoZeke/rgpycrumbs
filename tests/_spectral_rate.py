"""A rate report of spectral-instanton for the tests of the instanton commands."""

#: One temperature of the report that the quickstart of spectral-instanton prints.
ROW = {
    "temperature_k": 150.0,
    "status": "ok",
    "recommended": {
        "formula": "plain",
        "ln_kappa": 8.161391858098671,
        "bar": 0.4134683012818469,
        "reason": "far below the crossover temperature the two are the same rate",
    },
    "formula": "gaussian",
    "ln_kappa": 8.161391858098671,
    "stopping_bar": {
        "total": 8.018946192597123e-8,
        "continuum_estimate": 3.018319364613294e-8,
        "determinant": 6.617444900424222e-24,
        "orbit": 5e-8,
        "roundoff": 6.268279838284546e-12,
        "symmetry": 0.0,
        "products": 0.0,
    },
    "evaluations": {
        "forces": 1393,
        "solver_force_requests": None,
        "hvps": 3869,
        "exact_hvps": None,
        "hessians": None,
        "saddle_hvps": 1,
        "orbit_hvps": 3249,
        "determinant_hvps": 619,
        "gpridge": None,
    },
    "refusal": None,
    "wall_seconds": 0.014531945,
}


def document(*rows):
    """The report with these rows."""
    return {
        "schema_version": 1,
        "command": "rate",
        "system": "symmetric Eckart toy",
        "strictness": "certified",
        "kb_convention": "codata2018",
        "pes": "eckart",
        "provenance": {"git_sha": "<commit>", "crate_version": "0.16.0"},
        "crossover": {"temperature_k": 300.0},
        "results": list(rows),
    }
