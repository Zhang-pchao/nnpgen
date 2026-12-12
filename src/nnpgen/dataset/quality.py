"""Read-only checks on verified, periodic, fixed-type DP NPY frame indexes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

from ..utils import write_new_json


SCHEMA = "nnpgen.quality.v1"
POLICIES = ("error", "warning", "never")


def _location(row):
    return {key: row[key] for key in ("system", "set", "frame", "frame_id")}


def _source_frame(row):
    if row["source_id"] and row["source_frame"] is not None:
        return row["source_id"], row["source_frame"]
    return None


def _record(finding, limit, row, reference=None, **details):
    finding["count"] += 1
    if len(finding["examples"]) < limit:
        example = {"location": _location(row), **details}
        if reference is not None:
            example["reference"] = _location(reference)
        finding["examples"].append(example)


def _finding(severity="error"):
    return {"severity": severity, "count": 0, "examples": []}


def _accumulate(stats, count, minimum, maximum, mean):
    """Update pooled moments without retaining an array per frame."""
    total = stats.get("count", 0) + count
    stats.update(
        count=total,
        min=min(stats.get("min", minimum), minimum),
        max=max(stats.get("max", maximum), maximum),
        mean=stats.get("mean", 0.0) * ((total - count) / total) + mean * (count / total),
    )


def _closest_pair(coords, cell):
    """Exact periodic distances between distinct sites, in bounded pair blocks."""
    import numpy as np
    from ase.geometry import find_mic, minkowski_reduce

    # Reduce first: the shortest lattice vector may be much shorter than any
    # supplied cell edge, so rounding fractional displacements is insufficient.
    reduced, _ = minkowski_reduce(cell, pbc=True)
    best = (math.inf, -1, -1)
    block = 128
    for i in range(0, len(coords), block):
        a = coords[i:i + block]
        for j in range(i, len(coords), block):
            b = coords[j:j + block]
            delta = b[None, :, :] - a[:, None, :]
            _, lengths = find_mic(delta.reshape(-1, 3), reduced, pbc=True)
            distances = lengths.reshape(len(a), len(b))
            if i == j:
                distances[np.tril_indices(len(a))] = np.inf
            u, v = np.unravel_index(distances.argmin(), distances.shape)
            best = min(best, (float(distances[u, v]), i + int(u), j + int(v)))
    if not math.isfinite(best[0]):
        raise ValueError("Cannot compute finite minimum-image distances")
    return best


def _cross_checks(primary, against, findings, limit):
    """Count affected primary frames once per check, regardless of reference multiplicity."""
    first, alternative = {}, {}
    for ref in against:
        key = ref["geometry_sha256"]
        original = first.setdefault(key, ref)
        if original["labels_sha256"] != ref["labels_sha256"]:
            alternative.setdefault(key, ref)
    overlap = findings["shared_geometry"] = _finding()
    conflicts = findings["shared_geometry_conflicting_labels"] = _finding()
    for row in primary:
        key = row["geometry_sha256"]
        if key not in first:
            continue
        ref = first[key]
        _record(overlap, limit, row, ref)
        if ref["labels_sha256"] == row["labels_sha256"]:
            ref = alternative.get(key)
        if ref is not None:
            _record(conflicts, limit, row, ref)

    # Distinct frames can still come from the same trajectory. This is a
    # warning because time-block holdouts may intentionally share a source.
    shared = findings["shared_source"] = _finding("warning")
    by_source = {}
    for ref in against:
        if ref["source_id"]:
            by_source.setdefault(ref["source_id"], ref)
    for row in primary:
        source = row["source_id"]
        if source in by_source:
            _record(shared, limit, row, by_source[source], source_id=source)

    coverage = {}
    for name, get_key in (("group", lambda row: row["group"] or None), ("source_frame", _source_frame)):
        finding = findings[f"shared_{name}"] = _finding()
        known = {}
        missing = {}
        for side, rows in (("against", against), ("index", primary)):
            missing[side] = {"count": 0, "examples": []}
            for row in rows:
                key = get_key(row)
                if key is None:
                    _record(missing[side], limit, row)
                elif side == "against":
                    known.setdefault(key, row)
                elif key in known:
                    details = ({"group": key} if name == "group"
                               else {"source_id": key[0], "source_frame": key[1]})
                    _record(finding, limit, row, known[key], **details)
        coverage[name] = {
            "status": "unverified" if any(side["count"] for side in missing.values()) else "complete",
            "missing": missing,
        }
    return coverage


def _identity(index):
    return {"dataset_id": index.dataset_id, "sha256": index.sha256, "frames": len(index.rows)}


def quality_report(
    index: Path,
    *,
    against: Optional[Path] = None,
    max_force: Optional[float] = None,
    min_distance: Optional[float] = None,
    output: Optional[Path] = None,
    max_examples: int = 5,
    fail_on: str = "error",
) -> Dict[str, Any]:
    """Return diagnostics without changing either dataset or deciding scientific acceptance."""
    import numpy as np

    from .provenance import iter_frames, load_index

    if max_force is not None and (not math.isfinite(max_force) or max_force < 0):
        raise ValueError("--max-force must be finite and nonnegative")
    if min_distance is not None:
        if not math.isfinite(min_distance) or min_distance <= 0:
            raise ValueError("--min-distance must be finite and positive")
        try:
            import ase.geometry
        except ImportError as exc:
            raise RuntimeError("--min-distance requires ASE. Install nnpgen[analysis].") from exc
    if type(max_examples) is not int or max_examples < 0:
        raise ValueError("--max-examples must be a nonnegative integer")
    if fail_on not in POLICIES:
        raise ValueError(f"Unknown --fail-on policy: {fail_on}")

    primary = load_index(index)
    other = load_index(against) if against is not None else None
    if output is not None:
        output = Path(output).expanduser()
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Choose a new report path: {output}")
        output = output.resolve()
        for checked in (primary, other):
            if checked is not None and output.is_relative_to(checked.root):
                raise ValueError("Write the quality report outside the dataset roots")
    findings = {
        "duplicate_geometry": _finding("warning"),
        "conflicting_labels": _finding(),
        "invalid_cell": _finding(),
    }
    if max_force is not None:
        findings["high_force"] = _finding("warning")
    if min_distance is not None:
        findings["short_distance"] = _finding("warning")
    seen = {}
    groups = {}
    distance_frames = 0
    frames = 0
    for row, arrays in iter_frames(primary):
        frames += 1
        key = row["geometry_sha256"]
        if key in seen:
            _record(findings["duplicate_geometry"], max_examples, row, seen[key])
            if row["labels_sha256"] != seen[key]["labels_sha256"]:
                _record(findings["conflicting_labels"], max_examples, row, seen[key])
        else:
            seen[key] = row

        composition = tuple(tuple(item) for item in row["composition_key"])
        summary = groups.setdefault(composition, {
            "composition": row["composition"], "composition_key": row["composition_key"],
            "frames": 0, "energy_per_atom_eV": {}, "force_norm_eV_per_A": {},
        })
        summary["frames"] += 1
        energy = float(arrays["energy"]) / row["natoms"]
        forces = np.asarray(arrays["force"], dtype=float)
        norms = np.hypot.reduce(forces, axis=1)
        if not math.isfinite(energy) or not np.isfinite(norms).all():
            raise ValueError(f"Nonfinite energy per atom or force norm at {_location(row)}")
        atom = int(norms.argmax())
        peak = float(norms[atom])
        _accumulate(summary["energy_per_atom_eV"], 1, energy, energy, energy)
        _accumulate(summary["force_norm_eV_per_A"], len(norms), float(norms.min()), peak,
                    float(np.mean(norms, dtype=np.longdouble)))
        if max_force is not None and peak - max_force > 8 * math.ulp(max_force):
            _record(findings["high_force"], max_examples, row, atom=atom, force_norm_eV_per_A=peak)

        cell = np.asarray(arrays["box"], dtype=float)
        volume = float(np.linalg.det(cell))
        if not math.isfinite(volume) or volume <= 0 or np.linalg.matrix_rank(cell) < 3:
            _record(findings["invalid_cell"], max_examples, row,
                    signed_volume_A3=volume if math.isfinite(volume) else None)
        elif min_distance is not None and row["natoms"] > 1:
            distance, i, j = _closest_pair(np.asarray(arrays["coord"], dtype=float), cell)
            distance_frames += 1
            # Minimum-image wrapping can shift a threshold tie by a few ULPs.
            if min_distance - distance > 8 * math.ulp(min_distance):
                _record(findings["short_distance"], max_examples, row, atoms=[i, j], distance_A=distance)
    if not frames or frames != len(primary.rows):
        raise ValueError("Frame traversal did not match a nonempty index")
    del seen
    primary.check_unchanged()
    if other is not None:
        other.check_unchanged()
    coverage = _cross_checks(primary.rows, other.rows, findings, max_examples) if other is not None else {}
    unverified = any(check["status"] == "unverified" for check in coverage.values())
    errors = any(f["count"] and f["severity"] == "error" for f in findings.values())
    warnings = any(f["count"] and f["severity"] == "warning" for f in findings.values())
    status = "FAIL" if errors else "UNVERIFIED" if unverified else "WARN" if warnings else "PASS"
    report = {
        "schema": SCHEMA,
        "index": _identity(primary),
        "against": _identity(other) if other is not None else None,
        "status": status,
        "fail_on": fail_on,
        "policy_failed": (errors and fail_on == "error") or (status != "PASS" and fail_on == "warning"),
        "max_examples": max_examples,
        "thresholds": {"max_force_eV_per_A": max_force, "min_distance_A": min_distance},
        "distance_frames_checked": distance_frames,
        "compositions": [groups[key] for key in sorted(groups)],
        "findings": findings,
        "provenance_coverage": coverage,
        "scope": {
            "index": "Primary frame statistics only. Force norms pool atoms, energy per atom pools frames.",
            "geometry": "Exact indexed species, coordinates and cell. No wrapping, rotations or tolerance.",
            "duplicates": "Each repeat is compared to the first frame. Conflicts use exact indexed label hashes.",
            "against": "One count per matching primary frame. Exact groups, source IDs and source-frame pairs.",
            "cell": "Nonpositive or nonfinite determinant, or numerical rank below three.",
            "thresholds": "Within eight float64 ULPs of a threshold is treated as equality.",
            "distance": "Optional periodic minimum over distinct atoms. Invalid cells and singletons are skipped.",
            "examples": "Zero-based frame and atom indices. Reference is first occurrence or a matching against frame.",
            "limits": "No near-duplicate or temporal independence test. Findings do not establish physical validity.",
        },
    }
    if output is not None:
        write_new_json(output, report)
    return report


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--index", type=Path, required=True, help="Verified primary frame index.")
    parser.add_argument("--against", type=Path, help="Check another index for exact geometry and provenance overlap.")
    parser.add_argument("--output", type=Path, help="New JSON report outside the dataset roots.")
    parser.add_argument("--max-force", type=float, help="Flag a frame if any atom's force norm exceeds this value (eV/A).")
    parser.add_argument("--min-distance", type=float, help="Flag shorter periodic distances (angstrom). Requires ASE.")
    parser.add_argument("--max-examples", type=int, default=5, help="Examples per finding, 0 for counts only.")
    parser.add_argument("--fail-on", choices=POLICIES, default="error",
                        help="Exit nonzero on errors, also on warnings/unverified checks, or never for findings.")


def run(args: argparse.Namespace) -> Dict[str, Any]:
    report = quality_report(args.index, against=args.against, max_force=args.max_force,
                            min_distance=args.min_distance, max_examples=args.max_examples,
                            output=args.output, fail_on=args.fail_on)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if report["policy_failed"]:
        raise ValueError(f"Dataset quality findings triggered --fail-on {args.fail_on}")
    return report
