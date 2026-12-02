"""Build periodic chemical junctions on a shared silica backbone.

This module transfers whole pendant groups, never coordinate-slices atoms.
Geometry acceptance is separate from energetic or dynamical qualification.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.build import make_supercell
from ase.geometry import find_mic
from ase.io import read
from ase.neighborlist import neighbor_list
from scipy.optimize import linear_sum_assignment

BOND_LIMITS = {
    frozenset(("Si", "O")): 1.95,
    frozenset(("Si", "C")): 2.15,
    frozenset(("O", "H")): 1.20,
    frozenset(("C", "H")): 1.25,
}


def bonds(atoms):
    """Return directed, minimum-image candidate covalent bonds and image shifts."""
    i, j, d, shifts = neighbor_list("ijdS", atoms, max(BOND_LIMITS.values()))
    symbols = np.asarray(atoms.get_chemical_symbols())
    mask = np.array([
        dij < BOND_LIMITS.get(frozenset((symbols[ii], symbols[jj])), 0.0)
        for ii, jj, dij in zip(i, j, d)
    ])
    return i[mask], j[mask], d[mask], shifts[mask]


def graph(atoms):
    i, j, _, _ = bonds(atoms)
    adjacency = [set() for _ in atoms]
    for ii, jj in zip(i, j):
        adjacency[int(ii)].add(int(jj))
    return adjacency


def bridging_oxygens(atoms, adjacency=None):
    symbols = atoms.get_chemical_symbols()
    adjacency = graph(atoms) if adjacency is None else adjacency
    result = {}
    for i, symbol in enumerate(symbols):
        si = sorted(j for j in adjacency[i] if symbols[j] == "Si")
        if symbol == "O" and len(si) == 2:
            key = tuple(si)
            if key in result:
                raise ValueError("Multiple bridging oxygens for the same Si pair")
            result[key] = i
    return result


def mic(vectors, cell):
    vectors = np.asarray(vectors)
    shape = vectors.shape
    return find_mic(vectors.reshape(-1, 3), cell, [True, True, False])[0].reshape(shape)


def align_si(reference, donor, max_residual=0.5):
    """Find a translation and bijective Si mapping, allowing source reordering."""
    ri = np.flatnonzero(np.asarray(reference.get_chemical_symbols()) == "Si")
    di = np.flatnonzero(np.asarray(donor.get_chemical_symbols()) == "Si")
    if len(ri) != len(di):
        raise ValueError("Different Si counts")
    if not np.allclose(reference.cell.array[:2], donor.cell.array[:2], atol=1e-5, rtol=0):
        raise ValueError("Incommensurate lateral lattice")
    rp, dp = reference.positions[ri], donor.positions[di]
    shift = np.median(rp, axis=0) - np.median(dp, axis=0)
    for _ in range(20):
        delta = mic(dp[:, None, :] + shift - rp[None, :, :], reference.cell)
        distance = np.linalg.norm(delta, axis=2)
        x, y = linear_sum_assignment(distance)
        correction = delta[x, y].mean(axis=0)
        shift -= correction
        if np.linalg.norm(correction) < 1e-10:
            break
    delta = mic(dp[:, None, :] + shift - rp[None, :, :], reference.cell)
    distance = np.linalg.norm(delta, axis=2)
    x, y = linear_sum_assignment(distance)
    residual = distance[x, y]
    if residual.max() > max_residual:
        raise ValueError("Si mapping exceeds the registration residual limit")
    return dict(zip(di[x].tolist(), ri[y].tolist())), {
        "translation_A": shift.tolist(),
        "si_rms_residual_A": float(np.sqrt(np.mean(residual**2))),
        "si_max_residual_A": float(residual.max()),
    }


def proper_rotation(source_vectors, target_vectors):
    """Least-squares proper rotation for row vectors, with no bond stretching."""
    src = np.asarray(source_vectors, dtype=float)
    dst = np.asarray(target_vectors, dtype=float)
    src /= np.linalg.norm(src, axis=1)[:, None]
    dst /= np.linalg.norm(dst, axis=1)[:, None]
    if np.linalg.matrix_rank(src) < 2 or np.linalg.matrix_rank(dst) < 2:
        raise ValueError("A local orientation needs two non-collinear bridge vectors")
    u, _, vt = np.linalg.svd(src.T @ dst)
    sign = np.linalg.det(u @ vt)
    return u @ np.diag([1.0, 1.0, sign]) @ vt


def prepare_donor(reference, donor):
    """Validate backbone isomorphism and return intact, Si-anchored fragments."""
    rg, dg = graph(reference), graph(donor)
    mapping, registration = align_si(reference, donor)
    re = bridging_oxygens(reference, rg)
    de = bridging_oxygens(donor, dg)
    remapped = {tuple(sorted(mapping[x] for x in key)): value for key, value in de.items()}
    if set(re) != set(remapped):
        raise ValueError("Bridging Si-O-Si graphs differ")
    core = set(mapping) | set(de.values())
    symbols = donor.get_chemical_symbols()
    remaining = set(range(len(donor))) - core
    fragments = []
    while remaining:
        start = min(remaining)
        component, todo = set(), [start]
        while todo:
            i = todo.pop()
            if i in component:
                continue
            component.add(i)
            todo.extend(j for j in dg[i] if j not in core and j not in component)
        remaining -= component
        anchors = {j for i in component for j in dg[i] if j in core}
        if len(anchors) != 1 or symbols[next(iter(anchors))] != "Si":
            raise ValueError("Pendant group must attach to exactly one backbone Si")
        parent = next(iter(anchors))
        composition = Counter(symbols[i] for i in component)
        if composition not in (Counter({"C": 1, "H": 3}), Counter({"O": 1, "H": 1})):
            raise ValueError("Only intact CH3 and OH fragments are supported")
        ref_parent = mapping[parent]
        keys = sorted(key for key in re if ref_parent in key)
        if len(keys) != 2:
            raise ValueError("A functionalized Si must have two bridge neighbours")
        src_vectors = mic(np.array([donor.positions[remapped[key]] for key in keys])
                          - donor.positions[parent], donor.cell)
        dst_vectors = mic(np.array([reference.positions[re[key]] for key in keys])
                          - reference.positions[ref_parent], reference.cell)
        rotation = proper_rotation(src_vectors, dst_vectors)
        ids = sorted(component)
        relative = mic(donor.positions[ids] - donor.positions[parent], donor.cell)
        fragments.append({
            "parent": ref_parent, "symbols": [symbols[i] for i in ids],
            "positions": relative @ rotation, "source_ids": ids,
        })
    # Check the source before accepting any graft.
    source_validation = validate_slab(donor)
    if not source_validation["coordination_ok"]:
        raise ValueError("Donor has invalid covalent coordination")
    registration.update({
        "bridging_graph_identical": True, "bridge_oxygen_count": len(re),
        "fragments": len(fragments), "source_validation": source_validation,
    })
    return fragments, registration


def tiled_core(reference, repeat_a=5, repeat_b=3):
    adjacency = graph(reference)
    core_ids = sorted(set(np.flatnonzero(
        np.asarray(reference.get_chemical_symbols()) == "Si").tolist())
        | set(bridging_oxygens(reference, adjacency).values()))
    core = reference[core_ids]
    core.set_array("reference_id", np.asarray(core_ids, dtype=int))
    core.info = {}
    matrix = np.array([[repeat_a, 0, 0], [repeat_b, 2*repeat_b, 0], [0, 0, 1]])
    core = make_supercell(core, matrix, wrap=True)
    cell = core.cell.array.copy()
    cell[np.abs(cell) < 1e-5] = 0.0
    core.set_cell(cell)
    core.pbc = [True, True, False]
    return core


def decorate(core, fragments):
    """Wrap backbone first; attach complete fragments afterwards.

    A pendant crossing a patch edge stays with its parent until the final
    doubled cell is wrapped. Wrapping each decorated half separately is wrong.
    """
    result = core.copy()
    result.set_array("fragment_id", np.full(len(result), -1, dtype=int))
    result.set_array("parent_core", np.full(len(result), -1, dtype=int))
    by_parent = {}
    for fragment in fragments:
        by_parent.setdefault(fragment["parent"], []).append(fragment)
    fragment_id = 0
    for i, ref_id in enumerate(core.arrays["reference_id"]):
        for fragment in by_parent.get(int(ref_id), []):
            atoms = Atoms(fragment["symbols"],
                          positions=fragment["positions"] + core.positions[i])
            atoms.set_array("reference_id", np.full(len(atoms), -1, dtype=int))
            atoms.set_array("fragment_id", np.full(len(atoms), fragment_id, dtype=int))
            atoms.set_array("parent_core", np.full(len(atoms), i, dtype=int))
            result += atoms
            fragment_id += 1
    return result


def join_patches(left, right, axis="x", bottom_z=5.0):
    k = {"x": 0, "y": 1}[axis]
    if not np.allclose(left.cell.array[:2], right.cell.array[:2], atol=1e-5, rtol=0):
        raise ValueError("Patch lateral cells differ")
    a, b = left.copy(), right.copy()
    a.set_array("domain", np.zeros(len(a), dtype=int))
    b.set_array("domain", np.ones(len(b), dtype=int))
    b.positions += a.cell.array[k]
    b.cell = a.cell
    result = a + b
    cell = a.cell.array.copy()
    cell[k] *= 2
    # Vacuum is not doubled. Final wet builder will set the desired c length.
    cell[2, 2] = max(float(np.max(result.positions[:, 2])) + 15.0, 40.0)
    result.set_cell(cell)
    result.pbc = [True, True, False]
    result.positions[:, 2] += bottom_z - result.positions[:, 2].min()
    result.wrap(pbc=[True, True, False])
    result.info = {"construction": "shared_backbone_whole_ligand_graft",
                   "join_axis": axis, "unrelaxed_candidate": True}
    return result


def build_junction(reference, donor_a, donor_b, axis="x", repeat_a=5, repeat_b=3):
    fa, ra = prepare_donor(reference, donor_a)
    fb, rb = prepare_donor(reference, donor_b)
    core = tiled_core(reference, repeat_a, repeat_b)
    result = join_patches(decorate(core, fa), decorate(core, fb), axis)
    validation = validate_slab(result, axis)
    if not validation["geometry_ok"]:
        raise ValueError("Joined slab failed geometry validation: " + str(validation))
    return result, {"donor_a": ra, "donor_b": rb, "validation": validation}


def validate_slab(atoms, axis=None):
    i, j, d, shifts = bonds(atoms)
    symbols = np.asarray(atoms.get_chemical_symbols())
    adjacency = [Counter() for _ in atoms]
    for ii, jj in zip(i, j):
        adjacency[int(ii)][symbols[jj]] += 1
    bad = []
    for idx, symbol in enumerate(symbols):
        neighbours = adjacency[idx]
        good = False
        if symbol == "Si":
            good = (sum(neighbours.values()) == 4 and
                    set(neighbours) <= {"O", "C"})
        elif symbol == "O":
            good = neighbours in (Counter({"Si": 2}), Counter({"Si": 1, "H": 1}))
        elif symbol == "C":
            good = neighbours == Counter({"Si": 1, "H": 3})
        elif symbol == "H":
            good = sum(neighbours.values()) == 1 and set(neighbours) <= {"C", "O"}
        if not good:
            bad.append({"id": idx, "symbol": str(symbol), "neighbours": dict(neighbours)})
    ni, nj, nd = neighbor_list("ijd", atoms, 0.70)
    overlap_count = int(np.sum(ni < nj))
    ranges = {}
    for pair in ("Si-O", "Si-C", "O-H", "C-H"):
        p, q = pair.split("-")
        distances = d[(symbols[i] == p) & (symbols[j] == q)]
        if len(distances):
            ranges[pair] = [float(distances.min()), float(distances.max())]
    result = {
        "atoms": len(atoms), "composition": dict(Counter(symbols.tolist())),
        "coordination_ok": not bad, "bad_coordination_count": len(bad),
        "bad_coordination_first20": bad[:20],
        "pairs_below_0p70_A": overlap_count, "bond_ranges_A": ranges,
        "geometry_ok": not bad and overlap_count == 0,
        "qualification": "geometry_only_unrelaxed",
    }
    # Also screen nonbonded contacts using covalent-radius sums, not the
    # much larger 2.3 A liquid packing tolerance.
    from ase.data import covalent_radii
    ni, nj, nd = neighbor_list("ijd", atoms, 2.5)
    radii = covalent_radii[atoms.numbers]
    bonded = set(zip(i.tolist(), j.tolist()))
    close = [(int(a), int(b), float(c)) for a,b,c in zip(ni,nj,nd)
             if a < b and (int(a),int(b)) not in bonded
             and c < 0.75*(radii[a]+radii[b])]
    result["short_nonbonded_contacts"] = len(close)
    result["short_nonbonded_first20"] = close[:20]
    result["geometry_ok"] = result["geometry_ok"] and not close
    if axis is not None and "domain" in atoms.arrays:
        k = {"x": 0, "y": 1}[axis]
        domain = atoms.arrays["domain"]
        cross = ((domain[i] != domain[j]) & (symbols[i] == "Si") & (symbols[j] == "O"))
        internal = cross & (shifts[:, k] == 0)
        outer = cross & (shifts[:, k] != 0)
        result["seams"] = {
            "internal_SiO_bonds": int(internal.sum()),
            "periodic_SiO_bonds": int(outer.sum()),
            "internal_SiO_range_A": [float(d[internal].min()),float(d[internal].max())] if internal.any() else [],
            "periodic_SiO_range_A": [float(d[outer].min()),float(d[outer].max())] if outer.any() else [],
        }
        result["geometry_ok"] = (result["geometry_ok"] and internal.any() and outer.any())
        result["geometry_ok"] = bool(result["geometry_ok"])
    return result
