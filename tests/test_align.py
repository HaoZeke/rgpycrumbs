from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tests.conftest import skip_if_not_env

skip_if_not_env("align")

from ase import Atoms
from ase.build import molecule

from rgpycrumbs.geom.api.alignment import (
    AlignmentMethod,
    IRAConfig,
    _rmsd_single,
    align_structure_robust,
    calculate_rmsd_from_ref,
    ira_mod,
)

pytestmark = pytest.mark.align

requires_ira = pytest.mark.skipif(
    ira_mod is None, reason="IRA module not found in the current environment"
)


@pytest.fixture
def water_molecule():
    """Returns a standard water molecule for reference."""
    return molecule("H2O")


@pytest.fixture
def rotated_water(water_molecule):
    """Returns a water molecule rotated by 90 degrees."""
    mobile = water_molecule.copy()
    mobile.rotate(90, "z")
    return mobile


@pytest.fixture
def permuted_water(water_molecule):
    """Returns a water molecule with swapped hydrogen indices."""
    mobile = water_molecule.copy()
    # Swap the two hydrogen atoms (indices 1 and 2)
    indices = [0, 2, 1]
    permuted = Atoms(
        symbols=[mobile.get_chemical_symbols()[i] for i in indices],
        positions=mobile.positions[indices],
    )
    return permuted


class TestStructuralAlignment:
    """Focuses on the physical consistency of atomic properties during permutation."""

    def test_identity_alignment(self, water_molecule):
        """Checks if alignment of a structure with itself returns correct status."""
        ref = water_molecule.copy()
        mobile = water_molecule.copy()
        config = IRAConfig(enabled=False)

        result = align_structure_robust(ref, mobile, config)

        assert result.method == AlignmentMethod.ASE_PROCRUSTES
        assert np.allclose(mobile.positions, ref.positions)

    def test_ase_fallback_rotation(self, water_molecule, rotated_water):
        """Verifies that ASE Procrustes handles rotation when IRA is disabled."""
        config = IRAConfig(enabled=False)

        result = align_structure_robust(water_molecule, rotated_water, config)

        assert result.method == AlignmentMethod.ASE_PROCRUSTES
        assert np.allclose(rotated_water.positions, water_molecule.positions, atol=1e-5)

    @requires_ira
    def test_ira_permutation_success(self, water_molecule, permuted_water):
        """
        IRA match to verify permutation handling.
        """
        result = align_structure_robust(
            water_molecule, permuted_water, IRAConfig(enabled=True)
        )
        assert result.method == AlignmentMethod.IRA_PERMUTATION
        # The permuted water should now match the reference positions AND atomic order
        assert np.allclose(permuted_water.positions, water_molecule.positions)
        assert list(permuted_water.get_chemical_symbols()) == list(
            water_molecule.get_chemical_symbols()
        )

    @patch("rgpycrumbs.geom.api.alignment.ira_mod")
    def test_ira_failure_fallback(self, mock_ira_mod, water_molecule, rotated_water):
        """Ensures the code falls back to ASE if the IRA library raises an exception."""
        mock_ira_instance = MagicMock()
        mock_ira_mod.IRA.return_value = mock_ira_instance
        mock_ira_instance.match.side_effect = Exception("IRA Internal Error")

        config = IRAConfig(enabled=True)

        # Should catch exception and use ASE
        result = align_structure_robust(water_molecule, rotated_water, config)

        assert result.method == AlignmentMethod.ASE_PROCRUSTES
        assert np.allclose(rotated_water.positions, water_molecule.positions, atol=1e-5)

    @requires_ira
    def test_ase_fails_on_permutation_but_ira_succeeds(self):
        # Ammonia: swapping two hydrogens is a mirror operation, which no
        # proper rotation reproduces, so a rotation-only alignment keeps the
        # mismatch that a permutation-aware one removes. (In water the same
        # swap is a C2 rotation and both methods land on the same residual.)
        water_molecule = molecule("NH3")
        indices = [0, 2, 1, 3]
        permuted_water = Atoms(
            symbols=[water_molecule.get_chemical_symbols()[i] for i in indices],
            positions=water_molecule.positions[indices],
        )

        # A small distortion keeps the residuals away from exact zero.
        permuted_water.positions[1] += [0.05, 0.05, 0.0]

        # 3. Force ASE to handle the permuted/distorted water (IRA disabled)
        config_ase = IRAConfig(enabled=False)
        result_ase = align_structure_robust(
            water_molecule, permuted_water.copy(), config_ase
        )

        # ASE will minimize the error via rotation but cannot fix the local distortion
        # and the index mismatch simultaneously.
        ase_dist = np.linalg.norm(result_ase.atoms.positions - water_molecule.positions)

        # Let IRA handle the permuted water
        config_ira = IRAConfig(enabled=True)
        result_ira = align_structure_robust(
            water_molecule, permuted_water.copy(), config_ira
        )

        # IRA will first fix the permutation, then the subsequent alignment
        # will only see the small 0.05 displacement.
        ira_dist = np.linalg.norm(result_ira.atoms.positions - water_molecule.positions)

        # Assertions
        assert result_ase.method == AlignmentMethod.ASE_PROCRUSTES
        assert result_ira.method == AlignmentMethod.IRA_PERMUTATION

        # IRA should still produce a lower error because it correctly identifies
        # which hydrogen corresponds to the reference positions.
        assert ira_dist < ase_dist

    @requires_ira
    def test_mass_and_identity_sync(self, water_molecule):
        """
        Ensures that masses and identities follow the permutation.
        If we align a deuterated water where the D and H are swapped,
        the resulting structure must have the D at the correct reference index.
        """
        # 1. Setup reference: O at 0, H at 1, H at 2
        ref = water_molecule.copy()

        # 2. Setup mobile: Swap O and one H, and make that H a Deuterium
        # Original: [O, H, H] -> Permuted: [H(D), H, O]
        # Indices: [1, 2, 0]
        indices = [1, 2, 0]
        mobile = Atoms(symbols=["H", "H", "O"], positions=ref.positions[indices])
        # Set mass of the first atom (index 0) to Deuterium (~2.014)
        mobile.set_masses([2.014, 1.008, 15.999])

        # Slightly rotate to make it a real matching problem
        mobile.rotate(15, "x")

        config = IRAConfig(enabled=True)
        result = align_structure_robust(ref, mobile, config)

        assert result.method == AlignmentMethod.IRA_PERMUTATION

        # Check if the positions match the reference
        assert np.allclose(mobile.positions, ref.positions, atol=1e-5)

        # Check if atomic species were reordered to match reference [O, H, H]
        assert list(mobile.get_chemical_symbols()) == ["O", "H", "H"]

        # Check if the Deuterium mass followed the permutation.
        # The Deuterium was at index 0 of the mobile structure.
        # In the reference, O is at 0, H at 1, H at 2.
        # The mobile atom that was at index 0 (Deuterium) should now be at index 1 or 2.
        masses = mobile.get_masses()
        assert np.isclose(masses[0], 15.999, atol=1e-3)
        # One of the hydrogens must be the Deuterium
        assert any(np.isclose(m, 2.014, atol=1e-3) for m in masses[1:])

    @requires_ira
    def test_in_place_modification_verification(self, water_molecule):
        """
        Verifies that the original object is modified in-place.
        """
        ref = water_molecule.copy()
        mobile = water_molecule.copy()

        # Manually permute mobile
        mobile = mobile[[0, 2, 1]]
        mobile.rotate(45, "z")

        # Store the object ID to ensure it doesn't change
        original_id = id(mobile)

        align_structure_robust(ref, mobile, IRAConfig(enabled=True))

        # The ID should remain the same (in-place modification)
        assert id(mobile) == original_id
        # The content should be aligned
        assert np.allclose(mobile.positions, ref.positions, atol=1e-5)

    @requires_ira
    def test_subset_matching_nat1_less_than_nat2(self):
        """
        Verifies behavior when ref structure is a subset of the mobile structure.
        IRA supports nat1 <= nat2.
        """
        # Ref: Water (3 atoms)
        ref = molecule("H2O")

        # Mobile: Methane (5 atoms) - IRA should attempt to find the H2O shape within it
        # Note: This is a stress test for the permutation logic.
        mobile = molecule("CH4")

        # Move them apart
        mobile.translate([5.0, 5.0, 5.0])

        config = IRAConfig(enabled=True)
        # Should not crash and should return a result or handle the mismatch gracefully
        try:
            result = align_structure_robust(ref, mobile, config)
            # If IRA succeeds, the first 3 atoms of mobile should now match H2O
            if result.method == AlignmentMethod.IRA_PERMUTATION:
                assert len(mobile) == 5  # Total count remains the same
                assert list(mobile.get_chemical_symbols()[:3]) == ["O", "H", "H"]
        except ValueError:
            # If libira raises an error due to no congruent match found, that is also valid.
            pass


class TestParallelRMSD:
    """Tests for the parallelized RMSD calculation."""

    @staticmethod
    def _make_path(ref, n_images=6, max_disp=0.5):
        """Build a synthetic NEB-like path by progressively distorting atom positions.

        Uses internal distortions (not rigid-body transforms) so that
        Procrustes alignment cannot remove the displacement.
        """
        path = [ref.copy()]
        rng = np.random.default_rng(42)
        # Fixed random direction per atom, scaled by image index
        direction = rng.standard_normal(ref.positions.shape)
        direction /= np.linalg.norm(direction)
        for i in range(1, n_images):
            img = ref.copy()
            scale = max_disp * i / (n_images - 1)
            img.positions += direction * scale
            path.append(img)
        return path

    def test_reference_image_has_zero_rmsd(self, water_molecule):
        """RMSD of the reference with itself must be exactly 0."""
        path = self._make_path(water_molecule, n_images=5)
        # ref_atom is the first element of path (same object)
        rmsd = calculate_rmsd_from_ref(
            path, ira_instance=None, ref_atom=path[0], ira_kmax=1.8
        )
        assert rmsd[0] == 0.0

    def test_rmsd_values_non_negative(self, water_molecule):
        """All RMSD values must be >= 0."""
        path = self._make_path(water_molecule, n_images=8)
        rmsd = calculate_rmsd_from_ref(
            path, ira_instance=None, ref_atom=path[0], ira_kmax=1.8
        )
        assert np.all(rmsd >= 0.0)

    def test_rmsd_increases_along_path(self, water_molecule):
        """For a monotonically distorted path, RMSD from the first image should increase."""
        path = self._make_path(water_molecule, n_images=6)
        rmsd = calculate_rmsd_from_ref(
            path, ira_instance=None, ref_atom=path[0], ira_kmax=1.8
        )
        # Each successive image has larger internal distortion, so RMSD grows
        for i in range(1, len(rmsd)):
            assert rmsd[i] > rmsd[i - 1], f"RMSD[{i}] not > RMSD[{i - 1}]"

    def test_parallel_matches_sequential(self, water_molecule):
        """Parallel calculation must produce the same values as a sequential loop."""
        path = self._make_path(water_molecule, n_images=10)
        ref = path[0]
        config = IRAConfig(enabled=False, kmax=1.8)
        coords_ref = ref.get_positions()

        # Sequential baseline
        sequential = np.array(
            [_rmsd_single(ref, img, config, coords_ref) for img in path]
        )

        # Parallel via calculate_rmsd_from_ref
        parallel = calculate_rmsd_from_ref(
            path, ira_instance=None, ref_atom=ref, ira_kmax=1.8
        )

        np.testing.assert_allclose(parallel, sequential, atol=1e-12)

    def test_single_image_path(self, water_molecule):
        """Edge case: path with a single image (the reference itself)."""
        path = [water_molecule.copy()]
        rmsd = calculate_rmsd_from_ref(
            path, ira_instance=None, ref_atom=path[0], ira_kmax=1.8
        )
        assert rmsd.shape == (1,)
        assert rmsd[0] == 0.0

    def test_product_reference(self, water_molecule):
        """RMSD from the last image should be zero for that image, nonzero for others."""
        path = self._make_path(water_molecule, n_images=6)
        rmsd_p = calculate_rmsd_from_ref(
            path, ira_instance=None, ref_atom=path[-1], ira_kmax=1.8
        )
        assert rmsd_p[-1] == 0.0
        # All other images should have positive RMSD from product
        assert np.all(rmsd_p[:-1] > 0.0)

    @requires_ira
    def test_parallel_with_ira(self, water_molecule):
        """Parallel RMSD with IRA enabled should still produce consistent results."""
        path = self._make_path(water_molecule, n_images=6)
        ira_instance = ira_mod.IRA()

        rmsd = calculate_rmsd_from_ref(
            path, ira_instance=ira_instance, ref_atom=path[0], ira_kmax=1.8
        )
        assert rmsd[0] == 0.0
        assert np.all(rmsd >= 0.0)
        assert rmsd.shape == (6,)

    def test_ira_cannot_overestimate_fixed_order_kabsch_rmsd(self):
        """Guard against L_inf IRA permutations inflating L2 RMSD over fixed order."""
        from ase.build import minimize_rotation_and_translation

        ref = Atoms(
            numbers=[14, 14, 14, 7, 7, 7, 7],
            positions=[
                [7.0, 7.0, 7.0],
                [8.7, 7.0, 7.0],
                [7.85, 8.5, 7.0],
                [7.85, 6.2, 7.0],
                [6.6, 8.2, 7.0],
                [9.1, 8.2, 7.0],
                [7.85, 7.5, 8.5],
            ],
        )
        prod = Atoms(
            numbers=[14, 14, 14, 7, 7, 7, 7],
            positions=[
                [7.1, 6.9, 7.05],
                [8.55, 7.1, 6.95],
                [7.9, 8.4, 7.0],
                [7.85, 6.35, 6.9],
                [6.7, 8.2, 7.1],
                [10.6, 9.4, 8.0],
                [11.4, 10.0, 8.5],
            ],
        )

        # Compute exact fixed-order Kabsch RMSD baseline
        kabsch_copy = prod.copy()
        minimize_rotation_and_translation(ref, kabsch_copy)
        fixed_rmsd = float(
            np.sqrt(np.mean(np.sum((ref.positions - kabsch_copy.positions) ** 2, axis=1)))
        )

        # Mock an IRA call that swaps core and dissociated N atoms (bad L2 perm)
        mock_ira_mod = MagicMock()
        mock_ira_instance = MagicMock()
        mock_ira_mod.IRA.return_value = mock_ira_instance
        mock_ira_instance.match.return_value = (
            np.eye(3),
            np.zeros(3),
            np.array([0, 1, 2, 5, 4, 3, 6]),
            2.7021,
        )

        with patch("rgpycrumbs.geom.api.alignment.ira_mod", mock_ira_mod):
            rmsd_vals = calculate_rmsd_from_ref(
                [ref, prod], ira_instance=mock_ira_instance, ref_atom=ref, ira_kmax=14.0
            )

        assert rmsd_vals[0] == 0.0
        assert rmsd_vals[1] <= fixed_rmsd + 1e-12

    @requires_ira
    def test_dissociated_si3n4_ira_matches_brute_force_kabsch(self):
        """Real ira_mod on a dissociated Si3N4 -> Si3N2 + N2 pair must not exceed Kabsch."""
        from ase.build import minimize_rotation_and_translation

        ref = Atoms(
            numbers=[14, 14, 14, 7, 7, 7, 7],
            positions=[
                [7.0, 7.0, 7.0],
                [8.7, 7.0, 7.0],
                [7.85, 8.5, 7.0],
                [7.85, 6.2, 7.0],
                [6.6, 8.2, 7.0],
                [9.1, 8.2, 7.0],
                [7.85, 7.5, 8.5],
            ],
            cell=[14.0, 14.0, 14.0],
            pbc=[True, True, True],
        )
        prod = Atoms(
            numbers=[14, 14, 14, 7, 7, 7, 7],
            positions=[
                [7.1, 6.9, 7.05],
                [8.55, 7.1, 6.95],
                [7.9, 8.4, 7.0],
                [7.85, 6.35, 6.9],
                [6.7, 8.2, 7.1],
                [10.6, 9.4, 8.0],
                [11.4, 10.0, 8.5],
            ],
            cell=[14.0, 14.0, 14.0],
            pbc=[True, True, True],
        )

        # Fixed-order Kabsch baseline
        cand = prod.copy()
        minimize_rotation_and_translation(ref, cand)
        fixed_rmsd = float(
            np.sqrt(np.mean(np.sum((ref.positions - cand.positions) ** 2, axis=1)))
        )

        # Confirm raw ira_mod overestimates L2 RMSD on this dissociated cluster
        ira_instance = ira_mod.IRA()
        rot, trans, perm, _ = ira_instance.match(
            len(ref),
            ref.get_atomic_numbers(),
            ref.get_positions(),
            len(prod),
            prod.get_atomic_numbers(),
            prod.get_positions(),
            14.0,
        )
        raw_aligned = ((prod.get_positions() @ rot.T) + trans)[perm]
        raw_ira_rmsd = float(
            np.sqrt(np.mean(np.sum((ref.positions - raw_aligned) ** 2, axis=1)))
        )
        assert raw_ira_rmsd > fixed_rmsd + 0.15

        # Guarded calculate_rmsd_from_ref must eliminate the overestimate
        rmsd_vals = calculate_rmsd_from_ref(
            [ref, prod], ira_instance=ira_instance, ref_atom=ref, ira_kmax=14.0
        )
        assert rmsd_vals[0] == 0.0
        assert rmsd_vals[1] <= fixed_rmsd + 1e-12
        assert rmsd_vals[1] < raw_ira_rmsd - 0.15

    def test_geom_ira_calculate_rmsd_applies_rotation_transpose(self):
        """rgpycrumbs.geom.ira.calculate_rmsd must use R^T for row vectors."""
        import importlib
        import sys

        ref = Atoms("H2O", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        # 90 deg rotation around z: R maps (x, y, z) -> (-y, x, z)
        rot_90z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        # mobile has positions = ref @ R (so mobile @ R^T = ref)
        mobile = Atoms("H2O", positions=ref.positions @ rot_90z)

        mock_ira_mod = MagicMock()
        mock_instance = MagicMock()
        mock_instance.match.return_value = (
            rot_90z,
            np.zeros(3),
            np.array([0, 1, 2]),
            0.0,
        )
        mock_ira_mod.IRA.return_value = mock_instance

        with patch.dict(sys.modules, {"ira_mod": mock_ira_mod}):
            sys.modules.pop("rgpycrumbs.geom.ira", None)
            ira_helper = importlib.import_module("rgpycrumbs.geom.ira")
            rmsd = ira_helper.calculate_rmsd(ref, mobile)
            assert np.isclose(rmsd, 0.0, atol=1e-12)
