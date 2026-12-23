import numpy as np

from rgpycrumbs._numerics import blue_norm2


def _fragment_centroid(atoms, positions, indices, periodic):
    """Mean position. Periodic fragments are unwrapped about their first atom."""
    coords = positions[list(indices)]
    if not periodic or len(indices) == 1:
        return np.mean(coords, axis=0)
    ref = indices[0]
    vectors = atoms.get_distances(ref, list(indices), mic=True, vector=True)
    return positions[ref] + np.mean(vectors, axis=0)


def analyze_structure(
    atoms, covalent_scale: float = 1.2
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[list[int]],
    np.ndarray,
    list[tuple[float, str, str, float, float]],
]:
    """Find the distance matrix, bonds, fragments and inter-fragment distances.

    .. versionadded:: 1.0.0

    Parameters
    ----------
    atoms
        ASE Atoms object to analyze.
    covalent_scale
        Scaling factor applied to the covalent radii to determine bonding.
        Two atoms bond when their distance is less than the sum of their
        covalent radii times this factor.

    Returns
    -------
    tuple
        ``(distance_matrix, bond_matrix, fragments, centroid_distances,``
        ``corrected_distances)``, where:

        - ``distance_matrix``: pairwise distances between all atoms, under
          the minimum image convention.
        - ``bond_matrix``: adjacency matrix of the molecular graph, with
          ``bond_matrix[i, j] = 1`` if atoms ``i`` and ``j`` are bonded and
          ``0`` otherwise.
        - ``fragments``: one list of atom indices for each connected fragment.
        - ``centroid_distances``: pairwise distances between the centroids of
          the fragments. With PBC, fragments are unwrapped and the separation
          uses the minimum image.
        - ``corrected_distances``: one tuple
          ``(min_dist, symbol_i, symbol_j, covrad_sum, corrected_dist)`` for
          each pair of fragments, where ``min_dist`` is the shortest distance
          between their atoms, the symbols and ``covrad_sum`` belong to that
          closest pair, and ``corrected_dist`` is
          ``min_dist - covrad_sum * covalent_scale``.
    """
    from rgpycrumbs._aux import ensure_import

    ase = ensure_import("ase")
    ase_data = ensure_import("ase.data")
    ase_neighborlist = ensure_import("ase.neighborlist")
    scipy_cdist = ensure_import("scipy.spatial.distance")

    covalent_radii = ase_data.covalent_radii
    NeighborList = ase_neighborlist.NeighborList

    num_atoms = len(atoms)

    # 1. Calculate the distance matrix.
    distance_matrix = atoms.get_all_distances(
        mic=True
    )  # Use minimum image convention (MIC)

    # 2. Calculate the bond matrix.
    bond_matrix = np.zeros((num_atoms, num_atoms), dtype=int)
    radii = [covalent_radii[atom.number] for atom in atoms]  # Atomic numbers

    # More efficient with neighborlist
    neighbor_list = NeighborList(
        cutoffs=[covalent_scale * r for r in radii],  # Scaled cutoffs
        skin=0.0,  # No skin, we use the cutoffs directly
        bothways=True,  # Get both i->j and j->i
        self_interaction=False,  # No i->i connections
        primitive=ase.neighborlist.NewPrimitiveNeighborList,
    )
    neighbor_list.update(atoms)

    for i in range(num_atoms):
        indices, offsets = neighbor_list.get_neighbors(i)
        for j, _ in zip(indices, offsets, strict=False):
            bond_matrix[i, j] = 1

    # 3. Identify fragments iteratively. A recursive walk overflows once a
    # fragment is longer than the interpreter recursion limit.
    visited = [False] * num_atoms
    fragments = []
    neighbors = []
    for i in range(num_atoms):
        neighbors.append([j for j in range(num_atoms) if bond_matrix[i, j] == 1])

    for start in range(num_atoms):
        if visited[start]:
            continue
        stack = [start]
        component = []
        while stack:
            atom_index = stack.pop()
            if visited[atom_index]:
                continue
            visited[atom_index] = True
            component.append(atom_index)
            for neighbor_index in reversed(neighbors[atom_index]):
                if not visited[neighbor_index]:
                    stack.append(neighbor_index)
        fragments.append(component)

    # 4. Calculate Centroid Distances and *Corrected* Distances.
    num_fragments = len(fragments)
    centroid_distances = np.zeros((num_fragments, num_fragments))
    corrected_distances = []  # Initialize with infinity
    positions = atoms.get_positions()
    atomic_numbers = atoms.get_atomic_numbers()
    atomic_symbols = atoms.get_chemical_symbols()
    periodic = bool(np.any(atoms.pbc))
    if periodic and num_fragments > 1:
        from ase.geometry import find_mic

    if num_fragments > 1:
        for i in range(num_fragments):
            frag_i_positions = positions[fragments[i]]
            centroid_i = _fragment_centroid(atoms, positions, fragments[i], periodic)

            for j in range(i + 1, num_fragments):  # Iterate only over i < j
                frag_j_positions = positions[fragments[j]]
                centroid_j = _fragment_centroid(atoms, positions, fragments[j], periodic)
                if periodic:
                    _mic, mic_dist = find_mic(
                        np.asarray(centroid_j - centroid_i, dtype=float).reshape(1, 3),
                        atoms.cell,
                        atoms.pbc,
                    )
                    centroid_dist = float(np.reshape(mic_dist, -1)[0])
                    pair_distances = distance_matrix[np.ix_(fragments[i], fragments[j])]
                else:
                    centroid_dist = blue_norm2(centroid_i - centroid_j)
                    pair_distances = scipy_cdist.cdist(frag_i_positions, frag_j_positions)
                centroid_distances[i, j] = centroid_distances[j, i] = centroid_dist

                # Find closest pair of atoms and calculate corrected distance
                min_index_i, min_index_j = np.unravel_index(
                    np.argmin(pair_distances), pair_distances.shape
                )
                min_dist = pair_distances[min_index_i, min_index_j]

                atom_i_number = atomic_numbers[fragments[i][min_index_i]]
                atom_j_number = atomic_numbers[fragments[j][min_index_j]]
                atom_i_symbol = atomic_symbols[fragments[i][min_index_i]]
                atom_j_symbol = atomic_symbols[fragments[j][min_index_j]]
                covrad_sum = float(
                    covalent_radii[atom_i_number] + covalent_radii[atom_j_number]
                )

                corrected_distances.append(
                    (
                        float(min_dist),
                        atom_i_symbol,
                        atom_j_symbol,
                        covrad_sum,
                        float(min_dist - covrad_sum * covalent_scale),
                    )
                )

    return (
        distance_matrix,
        bond_matrix,
        fragments,
        centroid_distances,
        corrected_distances,
    )
