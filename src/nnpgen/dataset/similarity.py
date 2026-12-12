"""Periodic structure screening and representative selection, by exact composition."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from ..utils import write_new_json
from .manifest import _read_type_metadata
from .provenance import iter_frames, load_index

DESCRIPTORS = ("local", "pair")


def _backends():
    try:
        from ase.geometry import find_mic, minkowski_reduce
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise RuntimeError("Structure screening requires ASE and SciPy. Install nnpgen[analysis].") from exc
    return find_mic, minkowski_reduce, cKDTree


def options(descriptor="local", neighbors=None, bins=None):
    if descriptor not in DESCRIPTORS:
        raise ValueError("Unknown structure descriptor")
    if descriptor == "pair":
        if neighbors is not None or bins is not None:
            raise ValueError("--neighbors and --bins only apply to the local descriptor")
    else:
        neighbors = 4 if neighbors is None else neighbors
        bins = 8 if bins is None else bins
        if any(type(n) is not int or n < 1 for n in (neighbors, bins)):
            raise ValueError("--neighbors and --bins must be positive integers")
    return dict(descriptor=descriptor, neighbors=neighbors, bins=bins)


def _fingerprint(frame, species, descriptor, neighbors, bins):
    """Summarize rank distributions by element. No atom correspondence is needed."""
    import numpy as np

    cell = np.asarray(frame["box"], dtype=float)
    xyz = np.asarray(frame["coord"], dtype=float)
    vol = np.linalg.det(cell)
    if not math.isfinite(vol) or vol <= 0 or np.linalg.matrix_rank(cell) < 3:
        raise ValueError("Structure screening requires a right-handed, full-rank periodic cell")
    if descriptor == "pair":
        # Canonicalize pair direction. Opposite displacements may have tiny
        # differences after a triclinic minimum-image transformation.
        xyz = np.concatenate([xyz[g][np.lexsort(xyz[g].T[::-1])] for g in species])
        offset = 0
        canonical = []
        for g in species:
            canonical.append(np.arange(offset, offset + len(g)))
            offset += len(g)
        species = canonical
    diagonal = np.diag(cell)
    orthogonal = np.array_equal(cell, np.diag(diagonal))
    if not orthogonal:
        mic, reduce_cell, _ = _backends()
        reduced, _ = reduce_cell(cell, pbc=True)

    # Cell invariants also provide features for single-atom systems.
    lengths = np.linalg.norm(cell, axis=1)
    parts = [np.sort(lengths), np.array([(vol / len(xyz)) ** (1 / 3)])]
    for a, centers in enumerate(species):
        for b, others in enumerate(species):
            if descriptor == "pair" and a > b:
                continue
            count = len(others) - (a == b)
            if not count:
                continue
            k = count if descriptor == "pair" else min(count, neighbors)
            values = []
            # Bound pair-displacement temporaries, including ASE's image expansion.
            step = max(1, 16384 // len(others))
            for first in range(0, len(centers), step):
                block = centers[first:first + step]
                delta = xyz[block, None, :] - xyz[None, others, :]
                if orthogonal:
                    delta -= np.rint(delta / diagonal) * diagonal
                    d = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta))
                else:
                    _, d = mic(delta.reshape(-1, 3), reduced, pbc=True)
                    d = d.reshape(len(block), len(others))
                if descriptor == "pair":
                    values.append(d[block[:, None] < others] if a == b else d.ravel())
                else:
                    if a == b:
                        d[np.arange(len(block)), first + np.arange(len(block))] = np.inf
                    values.append(np.sort(np.partition(d, k - 1, axis=1)[:, :k], axis=1))
            data = np.concatenate(values)
            if descriptor == "local":
                data.sort(axis=0)
                edges = np.linspace(0, len(data), min(bins, len(data)) + 1, dtype=int)
                data = np.add.reduceat(data, edges[:-1], axis=0) / np.diff(edges)[:, None]
            else:
                data.sort()
            parts.append(data.ravel())
    vector = np.concatenate(parts)
    if not np.isfinite(vector).all():
        raise ValueError("Nonfinite structure descriptor")
    # Euclidean distance in this normalized space equals feature RMS in angstroms.
    return vector / math.sqrt(len(vector))


def _features(index, settings):
    import numpy as np

    _backends()
    groups = defaultdict(list)
    previous = None
    for row, frame in iter_frames(index):
        if row["system"] != previous:
            previous = row["system"]
            types = _read_type_metadata(index.root / previous)
            names = np.array(types["type_map"])[types["types"]]
            species = [np.flatnonzero(names == name) for name in sorted(set(names))]
        key = tuple(map(tuple, row["composition_key"]))
        groups[key].append((row, _fingerprint(frame, species, **settings)))
    index.check_unchanged()
    for key, entries in groups.items():
        rows, values = zip(*entries)
        groups[key] = rows, np.stack(values)
    return groups


def structure_links(index, threshold, settings):
    """All within-radius links, streamed per query to avoid a dense pair table."""
    import numpy as np

    tree_type = _backends()[2]
    for rows, vectors in _features(index, settings).values():
        # Collapse identical vectors before querying dense zero-radius clusters.
        unique, first, inverse = np.unique(vectors, axis=0, return_index=True, return_inverse=True)
        for i, j in enumerate(inverse.reshape(-1)):
            if first[j] != i:
                yield rows[i], rows[first[j]]
        tree = tree_type(unique)
        # Include boundary candidates despite differences in summation order.
        # Use the same final RMS test as the reported nearest-neighbor scores.
        radius = threshold * (1 + 8 * unique.shape[1] * np.finfo(float).eps)
        for i, vector in enumerate(unique):
            for j in tree.query_ball_point(vector, radius):
                if j < i and _distance(vector, unique[j]) <= threshold:
                    yield rows[first[i]], rows[first[j]]


def _distance(x, y):
    import numpy as np

    return float(np.linalg.norm(x - y))


def _nearest(vectors, reference):
    import numpy as np

    tree_type = _backends()[2]
    if reference is not None:
        _, indices = tree_type(reference).query(vectors)
    else:
        # Exclude only the same row. With ties the first result may be a peer.
        reference = vectors
        _, ids = tree_type(vectors).query(vectors, k=2)
        column = (ids[:, 0] == np.arange(len(vectors))).astype(int)
        indices = ids[np.arange(len(vectors)), column]
    scores = np.array([_distance(x, reference[j]) for x, j in zip(vectors, indices)])
    return scores, indices


def _location(row):
    return {key: row[key] for key in ("system", "set", "frame", "frame_id")}


def _select(rows, vectors, limit, prior):
    """Greedy farthest-point selection, optionally seeded by reference coverage."""
    import numpy as np

    scores = prior.copy() if prior is not None else None
    chosen = []
    for _ in range(min(limit, len(rows))):
        if scores is None:
            i = int(np.linalg.norm(vectors - vectors.mean(axis=0), axis=1).argmin())
        else:
            i = int(scores.argmax())
            if scores[i] == 0:
                break
        chosen.append(dict(location=_location(rows[i]), prior_distance_A=None if scores is None else float(scores[i])))
        update = np.linalg.norm(vectors - vectors[i], axis=1)
        scores = update if scores is None else np.minimum(scores, update)
    return {"selected": chosen, "remaining_max_distance_A": float(scores.max())}


def similarity_report(index, *, against=None, threshold=None, descriptor="local", neighbors=None,
                      bins=None, select=None, max_examples=5, all_neighbors=False, match_examples=False, output=None,
                      fail_on="never"):
    import numpy as np

    config = options(descriptor, neighbors, bins)
    if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
        raise ValueError("--threshold must be finite and nonnegative")
    if select is not None and (type(select) is not int or select < 1):
        raise ValueError("--select must be a positive integer")
    if type(max_examples) is not int or max_examples < 0 or fail_on not in ("never", "warning"):
        raise ValueError("Invalid example count or exit policy")
    primary = load_index(index)
    other = load_index(against) if against is not None else None
    if output is not None:
        output = Path(output).expanduser()
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Choose a new output path: {output}")
        if any(output.resolve().is_relative_to(x.root) for x in (primary, other) if x is not None):
            raise ValueError("Write the report outside the input roots")

    groups = _features(primary, config)
    pool = _features(other, config) if other else groups
    summaries = []
    total = matches = 0
    for key, (rows, vectors) in sorted(groups.items()):
        refs, ref_vectors = pool.get(key, ((), None))
        result = {"composition": rows[0]["composition"], "composition_key": rows[0]["composition_key"],
                  "frames": len(rows), "eligible_references_per_frame": len(refs) - int(other is None),
                  "dimensions": vectors.shape[1], "nearest_distance_A": None}
        distances = None
        if result["eligible_references_per_frame"]:
            distances, indices = _nearest(vectors, ref_vectors if other else None)
            if not np.isfinite(distances).all():
                raise ValueError("Nonfinite descriptor distance")
            total += len(rows)
            result["nearest_distance_A"] = dict(zip(
                ("min", "p05", "median", "p95", "max"), np.quantile(distances, [0, .05, .5, .95, 1]).tolist()))
            if threshold is not None:
                count = int((distances <= threshold).sum())
                result.update(within_threshold=count, fraction_within_threshold=count / len(rows))
                matches += count

            def witness(i):
                ref = refs[indices[i]]
                return dict(location=_location(rows[i]), reference=_location(ref),
                            distance_A=float(distances[i]),
                            exact_geometry=rows[i]["geometry_sha256"] == ref["geometry_sha256"])

            order = np.argsort(distances, kind="stable")
            result["closest"] = [witness(i) for i in order[:max_examples]]
            if match_examples:
                from .alignment import match_sites

                for item, i in zip(result["closest"], order):
                    item["site_match"] = match_sites(primary, rows[i], other or primary, refs[indices[i]])
            result["most_distant"] = [witness(i) for i in order[::-1][:max_examples]]
            if all_neighbors:
                result["nearest"] = [witness(i) for i in range(len(rows))]
        if select is not None:
            result["sampling"] = _select(rows, vectors, select, distances if other else None)
        summaries.append(result)

    status = ("WARN" if matches else "UNVERIFIED" if total < len(primary.rows) else
              "DESCRIPTIVE" if threshold is None else "PASS")
    report = dict(schema="nnpgen.similarity.v1", status=status, dataset_id=primary.dataset_id,
                  against_id=other.dataset_id if other else None, options=config, threshold_A=threshold,
                  frames=len(primary.rows), compared=total, without_peer=len(primary.rows) - total,
                  within_threshold=matches if threshold is not None else None,
                  fraction_within_threshold=matches / total if threshold is not None and total else None,
                  select_per_composition=select, compositions=summaries,
                  policy_failed=fail_on == "warning" and status != "PASS",
                  scope="RMS distance in periodic descriptor space. Candidates require review. "
                        "No proof of geometric equivalence, temporal independence or model accuracy.")
    primary.check_unchanged()
    if other:
        other.check_unchanged()
    if output is not None:
        write_new_json(output, report)
    return report


def add_descriptor_arguments(parser):
    parser.add_argument("--descriptor", choices=DESCRIPTORS, default="local",
                        help="Species-resolved local neighbor ranks or full sorted pair distances.")
    parser.add_argument("--neighbors", type=int, help="Local ranks per neighbor species (default 4).")
    parser.add_argument("--bins", type=int, help="Maximum pooled rank bins per center species (default 8).")


def add_arguments(parser):
    parser.add_argument("--index", type=Path, required=True, help="Primary periodic DP NPY index.")
    parser.add_argument("--against", type=Path, help="Reference index. Otherwise find peers within the primary index.")
    parser.add_argument("--threshold", type=float, help="Flag nearest descriptor RMS distances at or below this value (A).")
    add_descriptor_arguments(parser)
    parser.add_argument("--select", type=int, help="Propose up to N diverse additional frames per composition.")
    parser.add_argument("--max-examples", type=int, default=5, help="Examples per extreme per composition.")
    parser.add_argument("--match-examples", action="store_true",
                        help="Try element-wise periodic site assignment on closest examples with identical cells.")
    parser.add_argument("--all-neighbors", action="store_true", help="Include each matched frame and its nearest peer.")
    parser.add_argument("--output", type=Path, help="New JSON report outside input trees.")
    parser.add_argument("--fail-on", choices=("warning", "never"), default="never",
                        help="Use warning to require a cutoff, complete comparisons and no flagged candidates.")


def run(args):
    report = similarity_report(**vars(args))
    print(json.dumps(report, indent=2, allow_nan=False, sort_keys=True))
    if report["policy_failed"]:
        raise ValueError(f"Similarity policy failed: {report['status']}")
    return report
