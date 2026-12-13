# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Follow a five-site rearrangement through the isolated uv launchers."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def launch(script: str, *args: str, cwd: Path) -> None:
    uv = shutil.which("uv")
    if uv is None:
        raise FileNotFoundError("The atlas checks require uv")
    subprocess.run(
        [uv, "run", "--no-project", "--script", str(ROOT / script), *args],
        cwd=cwd,
        check=True,
        env={**os.environ, "MPLBACKEND": "Agg", "JAX_ENABLE_X64": "True"},
    )


def check(work: Path) -> None:
    launch("examples/neb/cluster_rotation.py", "cluster", cwd=work)
    cluster = work / "cluster"
    measurement = json.loads((cluster / "path.json").read_text())
    launch(
        "rgpycrumbs/eon/plt_neb.py",
        "--corpus",
        "cluster/readcon.db",
        "--surface-type",
        "grad_imq",
        "--field-noise",
        "0.00001",
        "--fixed-scale",
        "--rbf-smoothing",
        ".075",
        "--color-by-id",
        "--title",
        "Five sites exchange places",
        "--contact-cutoff",
        "1.32",
        "--atlas-dir",
        "atlas",
        cwd=work,
    )
    atlas = work / "atlas"
    manifest = json.loads((atlas / "manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((atlas / name).read_bytes()).hexdigest() == digest
    for stem in ("plan", "height"):
        assert (atlas / f"{stem}.pdf").read_bytes().startswith(b"%PDF")
        for suffix in (".png", "-web.png"):
            assert (atlas / (stem + suffix)).read_bytes().startswith(b"\x89PNG")
    path = np.genfromtxt(atlas / "path.csv", delimiter=",", names=True)
    assert manifest["images"] == len(path) == measurement["images"]
    np.testing.assert_array_equal(path["image"], np.arange(len(path)))
    assert manifest["highest_interior_image"] == measurement["highest"] == 7
    assert manifest["contact_cutoff"] == measurement["cutoff_angstrom"]
    np.testing.assert_allclose(
        path["energy"].max() - path["energy"][0],
        measurement["barrier_eV"],
        rtol=0,
        atol=1e-10,
    )
    count = len(path) * measurement["iterations"]
    assert manifest["samples"] == count
    with np.load(atlas / "field.npz", allow_pickle=False) as field:
        assert field["samples"].shape == (count, 2)
        prediction = field["prediction"]
        variance = field["relative_variance"]
        assert prediction.shape == variance.shape
        assert np.isfinite(prediction).all() and np.isfinite(variance).all()
        first_contour, last_contour = 0.05, 0.95
        assert variance.min() < first_contour < last_contour < variance.max()
    viewer = (atlas / "index.html").read_text()
    assert "Five sites exchange places" in viewer and "Relative variance" in viewer
    references = (atlas / "references.bib").read_text()
    assert "10.1016/j.mex.2026.103851" in references
    assert "10.1021/acs.jcim.0c00031" in references
    print(f"Verified both views, {count} observations and {len(path)} measured images")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check(Path(tmp))
