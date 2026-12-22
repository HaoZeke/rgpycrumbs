import logging
import threading
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
from ase import Atoms
from ase.build import minimize_rotation_and_translation

from rgpycrumbs._numerics import blue_norm2

# Attempt to import IRA once at the module level
try:
    from rgpycrumbs._aux import _import_from_parent_env

    ira_mod = _import_from_parent_env("ira_mod")
except ImportError:
    ira_mod = None

# IRA's Fortran workspace is process-global. Match calls must not overlap.
_IRA_LOCK = threading.Lock()


def _detach_native(value):
    """Copy arrays before the next IRA match reuses the Fortran workspace."""
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    return value


@dataclass(frozen=True)
class IRAMatchInputs:
    """Encapsulates the raw arrays required for an IRA graph match.

    .. versionadded:: 0.1.0
    """

    ref_count: int
    ref_numbers: np.ndarray
    ref_positions: np.ndarray
    mobile_count: int
    mobile_numbers: np.ndarray
    mobile_positions: np.ndarray
    kmax: float


@dataclass(frozen=True)
class IRAMatchResults:
    """Encapsulates the transformation outputs from the IRA algorithm.

    .. versionadded:: 0.1.0
    """

    rotation: np.ndarray  # $R$ matrix
    translation: np.ndarray  # $t$ vector
    permutation: np.ndarray  # $P$ index mapping
    hausdorff_dist: float  # $hd$ metric


@dataclass(frozen=True)
class IRAConfig:
    """Configuration parameters for the Iterative Rotations and Alignment.

    .. versionadded:: 0.1.0
    """

    enabled: bool = False
    kmax: float = 1.8


class AlignmentMethod(Enum):
    """Tracks which algorithm was successfully applied.

    .. versionadded:: 0.1.0
    """

    ASE_PROCRUSTES = auto()  # Standard rigid rotation/translation
    IRA_PERMUTATION = auto()  # Isomorphic mapping + alignment
    PERIODIC_TRANSLATION = auto()  # Mean minimum-image translation
    NONE = auto()  # No operation performed


@dataclass
class AlignmentResult:
    """
    Container for alignment outputs.

    .. versionadded:: 0.1.0

    :param atoms: The aligned structure (modified in-place, but returned for chaining).
    :param method: The specific algorithm that was used.
    """

    atoms: Atoms
    method: AlignmentMethod

    @property
    def used_ira(self) -> bool:
        """Helper to maintain backward compatibility with boolean checks."""
        return self.method == AlignmentMethod.IRA_PERMUTATION


def _apply_ira_alignment(
    ref_atoms: Atoms, mobile_atoms: Atoms, config: IRAConfig
) -> bool:
    """
    Performs the low-level IRA isomorphism and affine transformation.

    This function modifies mobile_atoms in-place. It returns True if the
    alignment succeeds, or False if an error occurs or IRA remains unavailable.
    """
    if not (config.enabled and ira_mod):
        return False

    if len(ref_atoms) > len(mobile_atoms):
        return False

    ira_instance = ira_mod.IRA()

    inputs = IRAMatchInputs(
        ref_count=len(ref_atoms),
        ref_numbers=ref_atoms.get_atomic_numbers(),
        ref_positions=ref_atoms.get_positions(),
        mobile_count=len(mobile_atoms),
        mobile_numbers=mobile_atoms.get_atomic_numbers(),
        mobile_positions=mobile_atoms.get_positions(),
        kmax=config.kmax,
    )

    with _IRA_LOCK:
        raw_output = ira_instance.match(
            inputs.ref_count,
            inputs.ref_numbers,
            inputs.ref_positions,
            inputs.mobile_count,
            inputs.mobile_numbers,
            inputs.mobile_positions,
            inputs.kmax,
        )
        raw_output = tuple(_detach_native(part) for part in raw_output)
    res = IRAMatchResults(*raw_output)

    order = np.asarray(res.permutation)
    if not np.array_equal(np.sort(order), np.arange(len(mobile_atoms))):
        msg = "IRA did not return a permutation of the mobile atoms"
        raise ValueError(msg)
    _apply_permutation(mobile_atoms, order)
    if not np.array_equal(mobile_atoms.numbers[: len(ref_atoms)], ref_atoms.numbers):
        msg = "IRA correspondence changes element identities"
        raise ValueError(msg)
    rotation = np.asarray(res.rotation, dtype=float)
    translation = np.asarray(res.translation, dtype=float)
    proper = (
        rotation.shape == (3, 3)
        and translation.shape == (3,)
        and np.isfinite(rotation).all()
        and np.isfinite(translation).all()
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        and float(np.linalg.det(rotation)) > 0
    )
    if proper:
        _transform(mobile_atoms, rotation.T, translation)
    else:
        # A mirror, a singular matrix, or a non-finite result cannot be applied.
        # Only the correspondence is reused for a physical path.
        _proper_match(ref_atoms, mobile_atoms)
    return True


def _transform(atoms, rotation, shift):
    """Apply a row-vector rotation consistently to positions and momenta."""
    atoms.positions[:] = atoms.positions @ rotation + shift
    if "momenta" in atoms.arrays:
        atoms.arrays["momenta"][:] = atoms.arrays["momenta"] @ rotation


def _superpose(ref, mobile):
    """Fit the matched prefix by a proper rotation, keeping any other atoms."""
    if len(ref) == 0:
        return
    if len(ref) > len(mobile):
        msg = "The reference has more atoms than the mobile structure"
        raise ValueError(msg)
    if len(ref) == len(mobile) and (ref.pbc.any() or mobile.pbc.any()):
        minimize_rotation_and_translation(ref, mobile)
        return
    a = mobile.positions[: len(ref)]
    b = ref.positions
    origin, centre = a.mean(axis=0), b.mean(axis=0)
    left, _, right = np.linalg.svd((a - origin).T @ (b - centre))
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    rotation = left @ right
    _transform(mobile, rotation, centre - origin @ rotation)


def _proper_match(ref, mobile):
    """Refine the assignment without reflecting the mobile structure.

    Equivalent atoms can exchange places in a reflected match. Start the
    species-preserving assignment from all three proper rotations obtained
    by reversing a singular direction of the improper optimum.
    """
    if len(ref) != len(mobile) or ref.pbc.any() or mobile.pbc.any():
        _superpose(ref, mobile)
        return
    a = mobile.positions
    b = ref.positions
    origin, centre = a.mean(axis=0), b.mean(axis=0)
    left, _, right = np.linalg.svd((a - origin).T @ (b - centre))
    best = mobile.copy()
    _superpose(ref, best)
    _polish_l2_permutation(ref, best)
    best_score = _rmsd_atoms(ref, best)
    if np.linalg.det(left @ right) < 0:
        for i in (0, 1):
            factors = np.ones(3)
            factors[i] = -1
            rotation = (left * factors) @ right
            trial = mobile.copy()
            _transform(trial, rotation, centre - origin @ rotation)
            _polish_l2_permutation(ref, trial)
            score = _rmsd_atoms(ref, trial)
            if score < best_score:
                best, best_score = trial, score
    _copy_aligned_state(mobile, best)


def _rmsd_atoms(ref_atoms: Atoms, mobile_atoms: Atoms) -> float:
    """Compute RMSD between aligned structures, respecting PBC if present."""
    delta = ref_atoms.get_positions() - mobile_atoms.get_positions()
    if np.any(ref_atoms.pbc) or np.any(mobile_atoms.pbc):
        from ase.geometry import find_mic

        periodic = ref_atoms if np.any(ref_atoms.pbc) else mobile_atoms
        delta, _ = find_mic(delta, periodic.cell, periodic.pbc)
    return float(blue_norm2(delta) / np.sqrt(len(delta)))


def _copy_aligned_state(dst: Atoms, src: Atoms) -> None:
    """Keep all per-atom arrays and constraints in the aligned order."""
    dst.arrays = {name: data.copy() for name, data in src.arrays.items()}
    dst.set_constraint(src.constraints)


def _apply_permutation(atoms: Atoms, perm: np.ndarray) -> None:
    """ASE slicing remaps identities, masses, labels and constraints together."""
    _copy_aligned_state(atoms, atoms[perm])


def _polish_l2_permutation(ref_atoms: Atoms, candidate: Atoms, max_iter: int = 8) -> bool:
    """Alternating species-preserving L2 assignment + Kabsch refinement.

    Minimizes the L2 RMSD monotonically starting from *candidate*'s current
    alignment by solving a per-species linear sum assignment on squared
    Euclidean distances and re-running Kabsch superimposition.

    Returns ``True`` if a non-identity permutation strictly reduced the RMSD.
    """
    if len(ref_atoms) != len(candidate):
        return False
    ref_nums = ref_atoms.get_atomic_numbers()
    cand_nums = candidate.get_atomic_numbers()
    if not np.array_equal(ref_nums, cand_nums):
        return False

    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        return False

    ref_pos = ref_atoms.get_positions()
    best_rmsd = _rmsd_atoms(ref_atoms, candidate)
    permuted_any = False
    unique_species = np.unique(ref_nums)
    n_atoms = len(ref_atoms)

    for _ in range(max_iter):
        cand_pos = candidate.get_positions()
        perm = np.arange(n_atoms, dtype=int)
        changed = False
        for z in unique_species:
            idx = np.flatnonzero(ref_nums == z)
            if len(idx) <= 1:
                continue
            diff = ref_pos[idx, None, :] - cand_pos[None, idx, :]
            cost = np.sum(diff * diff, axis=2)
            _, col_ind = linear_sum_assignment(cost)
            mapped = idx[col_ind]
            if not np.array_equal(mapped, idx):
                perm[idx] = mapped
                changed = True

        if not changed:
            break

        trial = candidate.copy()
        _apply_permutation(trial, perm)
        _superpose(ref_atoms, trial)
        trial_rmsd = _rmsd_atoms(ref_atoms, trial)
        if trial_rmsd < best_rmsd - 1e-12:
            _copy_aligned_state(candidate, trial)
            best_rmsd = trial_rmsd
            permuted_any = True
        else:
            break

    return permuted_any


def _periodic_positions(reference: Atoms, mobile: Atoms) -> np.ndarray:
    """Centre the closest images, preserving the unwrapped residual vectors."""
    from ase.geometry import find_mic

    cell = reference if reference.pbc.any() else mobile
    delta, _ = find_mic(mobile.positions - reference.positions, cell.cell, cell.pbc)
    images = reference.positions + delta
    # Mixed or skew cells need the metric-aware images selected by ASE.
    if cell.pbc.all() and cell.cell.orthorhombic:
        try:
            from readcon_ops import Frame, internal_motion
        except ModuleNotFoundError as error:
            if error.name != "readcon_ops":
                raise
        else:
            fixed = Frame(
                reference.positions,
                cell.cell,
                reference.get_chemical_symbols(),
                None,
                cell.pbc,
            )
            moving = Frame(
                images, cell.cell, mobile.get_chemical_symbols(), None, cell.pbc
            )
            return internal_motion(fixed, moving).r
    return images - delta.mean(axis=0)


def align_structure_robust(
    ref_atoms: Atoms,
    mobile_atoms: Atoms,
    ira_config: IRAConfig,
) -> AlignmentResult:
    """
    Aligns a mobile structure to a reference using IRA with an ASE fallback.

    .. versionadded:: 0.1.0

    This method minimizes the RMSD between the reference and mobile structures.
    It first attempts to solve the isomorphism problem (finding $P, R, t$)
    using IRA. Because IRA optimizes the $L_\\infty$ Hausdorff distance, its
    chosen permutation on strongly distorted or dissociated fragments can have
    a larger $L_2$ RMSD than rigid Procrustes alignment; when the input atoms
    share the same length and species ordering, the IRA result is guarded
    against fixed-order Procrustes alignment (with $L_2$ assignment polishing)
    so the returned RMSD never exceeds the fixed-order Kabsch optimum. If IRA
    fails or remains unavailable, it falls back to periodic translation (when
    PBC is active) or standard Procrustes superimposition (finding $R, t$) via
    ASE.

    :param ref_atoms: The fixed reference configuration.
    :param mobile_atoms: The configuration to align (modified in-place).
    :param ira_config: Configuration object with state of IRA and the adjacency
                       cutoff distance for IRA graph matching.
    :return: An AlignmentResult.
    """
    same_order = len(ref_atoms) == len(mobile_atoms) and np.array_equal(
        ref_atoms.get_atomic_numbers(), mobile_atoms.get_atomic_numbers()
    )

    ira_candidate = None
    try:
        cand = mobile_atoms.copy()
        if _apply_ira_alignment(ref_atoms, cand, ira_config):
            ira_candidate = cand
    except Exception as e:
        logging.debug(f"IRA alignment failed: {e}. Proceeding to fallback.")

    if ira_candidate is not None:
        if len(ref_atoms) == len(ira_candidate) and np.array_equal(
            ref_atoms.get_atomic_numbers(), ira_candidate.get_atomic_numbers()
        ):
            base_ira_rmsd = _rmsd_atoms(ref_atoms, ira_candidate)
            refined = ira_candidate.copy()
            _superpose(ref_atoms, refined)
            _polish_l2_permutation(ref_atoms, refined)
            if _rmsd_atoms(ref_atoms, refined) < base_ira_rmsd - 1e-12:
                ira_candidate = refined

        if same_order:
            rmsd_ira = _rmsd_atoms(ref_atoms, ira_candidate)

            ase_candidate = mobile_atoms.copy()
            _superpose(ref_atoms, ase_candidate)
            ase_permuted = _polish_l2_permutation(ref_atoms, ase_candidate)
            rmsd_ase = _rmsd_atoms(ref_atoms, ase_candidate)

            if rmsd_ase < rmsd_ira - 1e-9:
                logging.debug(
                    "IRA L_inf match gave larger L2 RMSD (%.6f > %.6f); "
                    "using lower-RMSD Procrustes alignment.",
                    rmsd_ira,
                    rmsd_ase,
                )
                _copy_aligned_state(mobile_atoms, ase_candidate)
                return AlignmentResult(
                    atoms=mobile_atoms,
                    method=(
                        AlignmentMethod.IRA_PERMUTATION
                        if ase_permuted
                        else AlignmentMethod.ASE_PROCRUSTES
                    ),
                )

        _copy_aligned_state(mobile_atoms, ira_candidate)
        return AlignmentResult(atoms=mobile_atoms, method=AlignmentMethod.IRA_PERMUTATION)

    if np.any(ref_atoms.pbc) or np.any(mobile_atoms.pbc):
        mobile_atoms.positions[:] = _periodic_positions(ref_atoms, mobile_atoms)
        return AlignmentResult(
            atoms=mobile_atoms, method=AlignmentMethod.PERIODIC_TRANSLATION
        )
    # Fallback to standard rigid superimposition
    _superpose(ref_atoms, mobile_atoms)
    return AlignmentResult(atoms=mobile_atoms, method=AlignmentMethod.ASE_PROCRUSTES)


def _rmsd_single(ref_atom, atom_i, config, coords_ref):
    """Align one image and return its RMSD (thread-safe on a copy)."""
    if atom_i is ref_atom:
        return 0.0
    mobile_copy = atom_i.copy()
    result = align_structure_robust(ref_atom, mobile_copy, config)
    coords_aligned = mobile_copy.get_positions()
    delta = coords_ref - coords_aligned
    if result.method is not AlignmentMethod.PERIODIC_TRANSLATION and (
        np.any(ref_atom.pbc) or np.any(atom_i.pbc)
    ):
        from ase.geometry import find_mic

        periodic = ref_atom if np.any(ref_atom.pbc) else atom_i
        delta, _ = find_mic(delta, periodic.cell, periodic.pbc)
    return float(blue_norm2(delta) / np.sqrt(len(delta)))


def calculate_rmsd_from_ref(
    atoms_list: list[Atoms], ira_instance, ref_atom: Atoms, ira_kmax: float
) -> np.ndarray:
    """
    Calculates the RMSD of each structure in a list relative to a reference.

    .. versionadded:: 1.0.0

    The function first attempts the IRA algorithm to handle atom permutations.
    If IRA fails or lacks the necessary library, the code falls back to
    standard ASE Procrustes alignment via `align_structure_robust`.

    Alignment of individual images is parallelized over threads; the
    IRA Fortran library and numpy both release the GIL.

    :param atoms_list: A list of ASE Atoms objects.
    :param ira_instance: An instantiated IRA object (or None).
    :param ref_atom: The reference Atoms object to align against.
    :param ira_kmax: kmax factor for IRA.
    :return: An array of RMSD values.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor

    config = IRAConfig(enabled=(ira_instance is not None), kmax=ira_kmax)
    coords_ref = ref_atom.get_positions()
    n = len(atoms_list)
    workers = min(n, os.cpu_count() or 4)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_rmsd_single, ref_atom, atoms_list[i], config, coords_ref)
            for i in range(n)
        ]
        rmsd_values = np.array([f.result() for f in futures])

    return rmsd_values
