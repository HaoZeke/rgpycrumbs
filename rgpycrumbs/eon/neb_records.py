# SPDX-License-Identifier: MIT
"""Use native band stamps for eOn and GPRidge figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _stamped(path):
    from chemparseplot.parse.eon import con_io

    return con_io.read_first_frame(path).metadata.get("neb_bead") is not None


def _job_corpus():
    """Let the parser discover jobs while keeping table-only readers usable."""
    try:
        from chemparseplot.parse.eon.con_io import find_job_corpus
    except ModuleNotFoundError as error:
        if error.name != "chemparseplot.parse.eon.con_io":
            raise
        return None
    return find_job_corpus()


def _source(settings):
    corpus = settings.get("corpus")
    source = settings["source"]
    if corpus is not None:
        if source != "eon" or settings.get("con_file") or settings.get("input_traj"):
            msg = "Use --corpus on its own to select the band and its structures"
            raise ValueError(msg)
        return Path(corpus)
    frames = settings.get("frames")
    if frames is not None:
        return frames if _is_band(frames) else None
    if settings.get("atoms_list") is not None:
        return None
    if source == "traj" and settings.get("input_traj"):
        from chemparseplot.parse.eon import con_io

        path = Path(settings["input_traj"])
        if path.is_dir() or (con_io.is_con_path(path) and _stamped(path)):
            return path
        return None
    if source != "eon" or settings["input_dat_pattern"] != "neb_*.dat":
        return None
    pattern = settings["input_path_pattern"]
    default = pattern == "neb_path_*.con"
    con = settings.get("con_file")
    if con is None and default:
        corpus = _job_corpus()
        if corpus is not None:
            return corpus
    from chemparseplot.parse.file_ import find_file_paths

    paths = find_file_paths(str(pattern))
    final = Path(con or "neb.con")
    if (default or con) and final.is_file() and _stamped(final) and final not in paths:
        paths.append(final)
    if paths:
        stamps = [_stamped(path) for path in paths]
        if all(stamps):
            return paths
        if any(stamps):
            msg = "Mixed stamped and legacy paths. Select one run with --input-path-pattern."
            raise ValueError(msg)
    return None


def _is_band(frames):
    return len(frames) and getattr(frames[0], "metadata", {}).get("neb_bead") is not None


def native_steps(settings):
    """Select stamped frames first, retaining explicit table input as a legacy path."""
    selected = _source(settings)
    ids = settings.get("trajectory_id")
    if ids is not None and not isinstance(ids, int) and not len(ids):
        ids = None
    if selected is None:
        if ids is not None:
            msg = "--trajectory-id needs a readcon-db corpus"
            raise ValueError(msg)
        return None
    from chemparseplot.parse.eon.neb_history import read_neb_history

    if isinstance(ids, int):
        ids = [ids]
    return read_neb_history(selected, trajectory_ids=ids)


def _match_reference(atoms, step, kmax, *, allow_reassignment=False):
    from rgpycrumbs._aux import ensure_import
    from rgpycrumbs.geom.api.alignment import IRAConfig, align_structure_robust

    target = step.atoms[int(np.argmax(step.energy))]
    ids = atoms.arrays.get("atom_id")
    if ids is not None:
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
            msg = "Reference atom IDs must be integers"
            raise ValueError(msg)
        rows = {int(v): i for i, v in enumerate(ids)}
        if len(rows) != len(atoms):
            msg = "Duplicate atom IDs in reference structure"
            raise ValueError(msg)
        wanted = target.arrays["atom_id"]
        if set(rows) == set(wanted):
            ordered = atoms[[rows[key] for key in wanted]]
            if np.array_equal(ordered.numbers, target.numbers):
                return ordered
        if not allow_reassignment:
            msg = "Reference atom IDs or species differ from this band. Check the mapping or use --alignment ira."
            raise ValueError(msg)
    if np.array_equal(target.numbers, atoms.numbers) and ids is None:
        return atoms
    if not np.array_equal(np.sort(target.numbers), np.sort(atoms.numbers)):
        msg = "A reference must have the same chemical composition as the band"
        raise ValueError(msg)
    ensure_import("ira_mod")
    config = IRAConfig(enabled=True, kmax=kmax)
    aligned = align_structure_robust(target, atoms.copy(), config).atoms
    if not np.array_equal(aligned.numbers, target.numbers):
        msg = "Could not match the reference atoms to this band"
        raise ValueError(msg)
    return aligned


def native_references(step, additional, alignment, kmax):
    """Use the same endpoints and alignment for reference points and beads."""
    from chemparseplot.parse.eon.neb import NebOverlayStructure, ase_read
    from chemparseplot.parse.eon.neb_history import native_rmsd
    from chemparseplot.parse.neb_utils import calculate_landscape_coords

    from rgpycrumbs._aux import ensure_import

    points = []
    first, last = step.atoms[0], step.atoms[-1]
    for path, label in additional:
        ref = ase_read(path)
        ordered = _match_reference(ref, step, kmax, allow_reassignment=alignment == "ira")
        if alignment == "ira":
            r, p = calculate_landscape_coords(
                [ref], ensure_import("ira_mod").IRA(), kmax, ref_a=first, ref_b=last
            )
        else:
            r, p = native_rmsd([ordered], (first, last))
        points.append(
            NebOverlayStructure(
                ordered, float(r[0]), float(p[0]), label or Path(path).stem
            )
        )
    return points


def draw_map(df, atoms, references, settings, fit_cfg):
    """Write a 2D plan and molecular strip, optionally with an energy relief."""
    import matplotlib.pyplot as plt
    from chemparseplot.parse.eon.neb import estimate_rbf_smoothing
    from chemparseplot.plot.neb_map import fit_neb_map, plot_neb_map
    from chemparseplot.plot.structs import convert_energy

    unit = settings["energy_unit"]

    def convert(key):
        return convert_energy(df[key].to_numpy(), unit)

    scale = settings.get("rbf_smoothing")
    if scale is None:
        scale = estimate_rbf_smoothing(df)
    data = fit_neb_map(
        df["r"].to_numpy(),
        df["p"].to_numpy(),
        convert("z"),
        steps=df["step"].to_numpy(),
        grad_r=convert("grad_r"),
        grad_p=convert("grad_p"),
        references=references,
        project_path=settings["project_path"],
        method=settings["surface_type"],
        rbf_smooth=scale,
        fit_last=settings["landscape_path"] == "last",
        n_inducing=settings.get("n_inducing"),
        surface_fit=fit_cfg,
        support_radius=settings.get("support_radius"),
    )
    if folder := settings.get("atlas_dir"):
        import os

        from chemparseplot.plot.neb_viewer import write_neb_atlas

        from rgpycrumbs._citations import is_suppressed

        silent = is_suppressed() or os.getenv("CHEMPARSEPLOT_NO_CITE", "") not in {
            "",
            "0",
        }
        return write_neb_atlas(
            folder,
            data,
            atoms,
            title=settings["title"],
            energy_unit=unit,
            color_by_id=settings.get("color_by_id", False),
            contact_cutoff=settings.get("contact_cutoff"),
            cmap=settings.get("cmap_landscape"),
            include_bibtex=not silent,
        )
    output = Path(settings["output_file"]) if settings.get("output_file") else None
    web_only = output is not None and output.suffix.lower() == ".html"
    viewer = output if web_only else settings.get("interactive_html")
    if viewer:
        from chemparseplot.plot.neb_viewer import write_neb_explorer

        viewer = Path(viewer)
        viewer.parent.mkdir(exist_ok=True, parents=True)
        write_neb_explorer(
            viewer,
            data,
            atoms,
            title=settings["title"],
            energy_unit=unit,
            color_by_id=settings.get("color_by_id", False),
            contact_cutoff=settings.get("contact_cutoff"),
            cmap=settings.get("cmap_landscape"),
        )
        if web_only or output is None:
            return viewer
    fig = plot_neb_map(
        data,
        atoms,
        title=settings["title"],
        energy_unit=unit,
        color_by_id=settings.get("color_by_id", False),
        show_height=settings["landscape_mode"] == "relief",
        theme=settings.get("theme", "ruhi"),
        cmap=settings.get("cmap_landscape"),
    )
    try:
        if output is None:
            plt.show()
            return None
        output.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(output, dpi=settings["dpi"], facecolor=fig.get_facecolor())
        return output
    finally:
        plt.close(fig)


def paired_paths(tables, paths):
    """Match legacy eOn steps by numeric identity, never by list position."""
    import re

    def indexed(items):
        by_id = {}
        for path in items:
            match = re.search(r"([0-9]+)$", path.stem)
            if not match:
                msg = (
                    f"A multistep legacy path needs a numeric step suffix on {path.name}"
                )
                raise ValueError(msg)
            key = int(match[1])
            if key in by_id:
                msg = f"Duplicate legacy step {key}"
                raise ValueError(msg)
            by_id[key] = path
        return by_id

    if len(tables) == len(paths) == 1 and not any(
        p.stem[-1].isdigit() for p in (tables[0], paths[0])
    ):
        return tables, paths
    data, geometries = indexed(tables), indexed(paths)
    if not data or data.keys() != geometries.keys():
        msg = "Unpaired legacy energy or coordinate files. Select matching step numbers."
        raise ValueError(msg)
    order = sorted(data)
    return [data[i] for i in order], [geometries[i] for i in order]
