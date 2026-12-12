"""Optional periodic, species-preserving alignment of two verified example frames."""

from __future__ import annotations

import math
from collections import defaultdict

from .manifest import _read_type_metadata
from .provenance import _fingerprints, _frame, _open_arrays


# Bound both the largest dense assignment and the work over all trial shifts.
MAX_SPECIES_SITES = 1024
MAX_COST_ENTRIES = 8 * 1024**2


def _sites(index, row):
    import numpy as np

    group = index.root / row["system"]
    types = _read_type_metadata(group)
    names = [types["type_map"][int(i)] for i in types["types"]]
    positions = defaultdict(list)
    for i, name in enumerate(names):
        positions[name].append(i)
    ordered = sorted(positions)
    counts = [[name, len(positions[name])] for name in ordered]
    frame = _frame(_open_arrays(group / row["set"]), row["frame"])
    codes = {name: i for i, name in enumerate(ordered)}
    geometry, _ = _fingerprints(frame, np.array([codes[name] for name in names]), counts)
    if geometry != row["geometry_sha256"] or counts != row["composition_key"]:
        raise ValueError("Example geometry changed since indexing")
    xyz = np.asarray(frame["coord"], dtype=float)
    # Sort within each species so changing atom order does not change the anchor.
    sites = []
    for name in ordered:
        coords = xyz[positions[name]]
        sites.append(coords[np.lexsort(coords.T[::-1])])
    return np.asarray(frame["box"], dtype=float), sites


def _evaluate(a, b, shift, mic, assign):
    import numpy as np

    residuals = []
    for left, right in zip(a, b):
        translated = left + shift
        n = len(left)
        cost = np.empty((n, n))
        # Bound temporary displacement arrays, including ASE's periodic images.
        step = max(1, 8192 // n)
        for i in range(0, n, step):
            delta = translated[i:i + step, None, :] - right[None, :, :]
            vectors = mic(delta.reshape(-1, 3))
            cost[i:i + step] = np.einsum("ij,ij->i", vectors, vectors).reshape(-1, n)
        if not np.isfinite(cost).all():
            raise ValueError("Nonfinite site assignment costs")
        source, target = assign(cost)
        residuals.append(mic(translated[source] - right[target]))
    delta = np.concatenate(residuals)
    distances = np.hypot.reduce(delta, axis=1)
    peak = float(distances.max())
    rms = peak * math.sqrt(float(np.mean((distances / peak) ** 2))) if peak else 0.0
    return (rms, peak), delta.mean(axis=0)


def match_sites(index, row, other, ref):
    """Return a feasible alignment for the indexed pair, without any rotation fit.

    A fixed site of the rarest species is tried against all corresponding sites.
    Include zero translation and refine the best trial once. The RMS is an upper
    bound on the minimum over translations and assignments. The maximum is for
    that same assignment, not a separate minimax objective.
    """
    import numpy as np

    result = {
        "status": "UNVERIFIED", "rms_A": None, "max_A": None,
        "method": "Periodic minimum-image squared-cost assignment by species, rare-site translations and one refinement.",
        "limitation": "Feasible RMS upper bound. No rotation fit or guarantee of globally optimal translation.",
    }
    if row["composition_key"] != ref["composition_key"]:
        return dict(result, reason="Different species or counts")
    counts = [n for _, n in row["composition_key"]]
    entries = (min(counts) + 2) * sum(n * n for n in counts)
    if max(counts) > MAX_SPECIES_SITES or entries > MAX_COST_ENTRIES:
        return dict(result, reason=f"Exceeds {MAX_SPECIES_SITES} sites per species or {MAX_COST_ENTRIES} cost entries")

    cell, left = _sites(index, row)
    other_cell, right = _sites(other, ref)
    if not np.array_equal(cell, other_cell):
        return dict(result, reason="Different cell matrices")
    volume = float(np.linalg.det(cell))
    if not math.isfinite(volume) or volume <= 0 or np.linalg.matrix_rank(cell) < 3:
        return dict(result, reason="Expected a positive-volume, full-rank cell")
    try:
        from ase.geometry import find_mic, minkowski_reduce
        from scipy.optimize import linear_sum_assignment
    except ImportError as exc:
        raise RuntimeError("Site matching requires ASE and SciPy. Install nnpgen[analysis].") from exc

    diagonal = np.diag(cell)
    orthogonal = np.array_equal(cell, np.diag(diagonal))
    if not orthogonal:
        reduced, _ = minkowski_reduce(cell, pbc=True)

    def mic(delta):
        if orthogonal:
            return delta - np.rint(delta / diagonal) * diagonal
        return find_mic(delta, reduced, pbc=True)[0]

    rare = counts.index(min(counts))
    shifts = np.vstack((np.zeros(3), right[rare] - left[rare][0]))
    best = (math.inf, math.inf)
    for shift in shifts:
        score, offset = _evaluate(left, right, shift, mic, linear_sum_assignment)
        if score < best:
            best, refined = score, shift - offset
        if best[0] == 0:
            break
    if best[0] > 0:
        score, _ = _evaluate(left, right, refined, mic, linear_sum_assignment)
        best = min(best, score)
    return dict(result, status="COMPUTED", rms_A=best[0], max_A=best[1])
