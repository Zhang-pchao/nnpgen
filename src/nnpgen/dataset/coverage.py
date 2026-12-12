"""Composition-resolved, frame-weighted coverage of indexed periodic datasets."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from ..utils import write_new_json
from .provenance import iter_frames, load_index


SCHEMA = "nnpgen.coverage.v1"
METRICS = ("energy_per_atom_eV", "max_force_eV_per_A", "rms_force_eV_per_A",
           "volume_per_atom_A3", "number_density_atoms_per_A3")


def _location(row):
    return {k: row[k] for k in ("frame_id", "system", "set", "frame", "source_id", "source_frame")}


def _measure(row, arrays):
    import numpy as np

    n = row["natoms"]
    cell = np.asarray(arrays["box"], dtype=float)
    volume = float(np.linalg.det(cell))
    if not math.isfinite(volume) or volume <= 0 or np.linalg.matrix_rank(cell) != 3:
        raise ValueError(f"Expected a finite, positive-volume, full-rank cell at {_location(row)}")
    norms = np.hypot.reduce(np.asarray(arrays["force"], dtype=float), axis=1)
    peak = float(norms.max())
    # Scale first so squaring large but finite forces cannot overflow.
    rms = peak * math.sqrt(float(np.mean((norms / peak) ** 2))) if peak else 0.0
    values = (float(arrays["energy"]) / n, peak, rms, volume / n, n / volume)
    if not all(map(math.isfinite, values)) or values[3] <= 0:
        raise ValueError(f"Unrepresentable coverage metric at {_location(row)}")
    return values


def _collect(index, limit):
    import numpy as np

    groups = defaultdict(list)
    sources, atom_counts, frame_counts = Counter(), Counter(), Counter()
    missing = []
    values = np.empty((len(index.rows), len(METRICS)), dtype=float)
    frames = 0
    for row, arrays in iter_frames(index):
        key = tuple(map(tuple, row["composition_key"]))
        groups[key].append(frames)
        for name, count in key:
            atom_counts[name] += count
            frame_counts[name] += 1
        if row["source_id"] is not None:
            sources[row["source_id"]] += 1
        elif len(missing) < limit:
            missing.append(_location(row))
        values[frames] = _measure(row, arrays)
        frames += 1
    if not frames or frames != len(index.rows):
        raise ValueError("Coverage requires a complete nonempty frame index")
    summary = {
        "dataset_id": index.dataset_id, "sha256": index.sha256, "frames": frames,
        "elements": {name: {"atoms": atom_counts[name], "frames": frame_counts[name]}
                     for name in sorted(atom_counts)},
        "frames_by_source": dict(sorted(sources.items())),
        "frames_without_source": frames - sum(sources.values()),
        "missing_source_examples": missing,
    }
    return summary, groups, values


def _quantiles(values):
    import numpy as np

    with np.errstate(over="ignore", invalid="ignore"):
        result = np.quantile(values.astype(np.longdouble), [0, .05, .5, .95, 1], axis=0)
    if not np.isfinite(result).all():
        raise ValueError("Coverage quantiles exceed the supported numerical range")
    names = ("min", "p05", "median", "p95", "max")
    return {metric: dict(zip(names, column.tolist())) for metric, column in zip(METRICS, result.astype(float).T)}


def _wasserstein(a, b):
    """Integrate the absolute difference of two empirical CDFs on their joint support."""
    import numpy as np

    a, b = np.sort(a), np.sort(b)
    grid = np.union1d(a, b)
    cdf_a = np.searchsorted(a, grid[:-1], side="right") / len(a)
    cdf_b = np.searchsorted(b, grid[:-1], side="right") / len(b)
    with np.errstate(over="ignore", invalid="ignore"):
        result = float(np.sum(np.diff(grid.astype(np.longdouble)) * np.abs(cdf_a - cdf_b)))
    if not math.isfinite(result):
        raise ValueError("Coverage distance exceeds the supported numerical range")
    return result


def _compare(values, reference, indices, rows, finding, limit):
    import numpy as np

    result = {}
    outside = np.zeros_like(values, dtype=bool)
    for i, metric in enumerate(METRICS):
        x, y = values[:, i], reference[:, i]
        low, high = float(y.min()), float(y.max())
        below = x < low - 8 * math.ulp(low)
        above = x > high + 8 * math.ulp(high)
        outside[:, i] = below | above
        result[metric] = {
            "below": int(below.sum()), "above": int(above.sum()), "wasserstein_1": _wasserstein(x, y),
        }
    affected = np.flatnonzero(outside.any(axis=1))
    finding["count"] += len(affected)
    for j in affected[:limit - len(finding["examples"])]:
        row = rows[indices[j]]
        finding["examples"].append({
            "location": _location(row), "composition_key": row["composition_key"],
            "outside": {METRICS[i]: float(values[j, i]) for i in np.flatnonzero(outside[j])},
        })
    return {"frames_outside": len(affected), "metrics": result}


def coverage_report(index, *, against=None, output=None, max_examples=5, fail_on="never"):
    """Summarize the primary index and optionally compare it to a reference index."""
    if type(max_examples) is not int or max_examples < 0:
        raise ValueError("--max-examples must be a nonnegative integer")
    if fail_on not in ("never", "warning"):
        raise ValueError("Expected --fail-on never or warning")
    primary = load_index(index)
    other = load_index(against) if against is not None else None
    if output is not None:
        output = Path(output).expanduser()
        if output.is_symlink() or output.exists():
            raise FileExistsError(f"Choose a new report path: {output}")
        output = output.resolve()
        if any(output.is_relative_to(i.root) for i in (primary, other) if i is not None):
            raise ValueError("Write the report outside the dataset roots")

    summary, groups, values = _collect(primary, max_examples)
    reference, ref_groups, ref_values = None, {}, None
    findings = {}
    if other is not None:
        reference, ref_groups, ref_values = _collect(other, max_examples)
        unseen = set(summary["elements"]) - set(reference["elements"])
        findings = {k: {"count": 0, "examples": []}
                    for k in ("unseen_element", "unseen_composition", "outside_reference_range")}
        findings["unseen_element"]["elements"] = sorted(unseen)

    compositions = []
    for key in sorted(set(groups) | set(ref_groups)):
        ids, ref_ids = groups.get(key, []), ref_groups.get(key, [])
        item = {
            "composition_key": [list(pair) for pair in key],
            "composition": "".join(f"{name}{count}" for name, count in key),
            "frames": len(ids), "index": _quantiles(values[ids]) if ids else None,
        }
        if other is not None:
            item["reference_frames"] = len(ref_ids)
            item["against"] = _quantiles(ref_values[ref_ids]) if ref_ids else None
            if not ref_ids:
                names = sorted(name for name, _ in key if name in unseen)
                for kind in ("unseen_composition", "unseen_element"):
                    if kind == "unseen_element" and not names:
                        continue
                    finding = findings[kind]
                    finding["count"] += len(ids)
                    for j in ids[:max_examples - len(finding["examples"])]:
                        finding["examples"].append({"location": _location(primary.rows[j]),
                                                    "unseen_elements": names, "composition_key": item["composition_key"]})
            elif ids:
                item["comparison"] = _compare(values[ids], ref_values[ref_ids], ids, primary.rows,
                                              findings["outside_reference_range"], max_examples)
        compositions.append(item)

    incomplete = any(side and side["frames_without_source"] for side in (summary, reference))
    warning = any(finding["count"] for finding in findings.values())
    status = "WARN" if warning else "UNVERIFIED" if incomplete else "PASS"
    report = {
        "schema": SCHEMA, "status": status, "fail_on": fail_on,
        "policy_failed": fail_on == "warning" and status != "PASS", "max_examples": max_examples,
        "index": summary, "against": reference, "compositions": compositions, "findings": findings,
        "scope": {
            "units": "Assume eV and angstrom. No unit, label method or energy-zero alignment.",
            "weights": "Each frame contributes once per metric. RMS is over atomic force vector norms.",
            "comparison": "Primary versus reference within identical species counts. Each metric is univariate.",
            "ranges": "Reference extrema with eight float64 ULPs of slack. Findings count primary frames.",
            "limits": "No local geometry, independence or model accuracy assessment. No frames removed.",
        },
    }
    primary.check_unchanged()
    if other is not None:
        other.check_unchanged()
    if output is not None:
        write_new_json(output, report)
    return report


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--index", required=True, type=Path, help="Primary index, e.g. the test split.")
    parser.add_argument("--against", type=Path, help="Optional reference index, e.g. the training split.")
    parser.add_argument("--output", type=Path, help="New JSON report outside the datasets.")
    parser.add_argument("--max-examples", type=int, default=5, help="Maximum examples per finding and source gap.")
    parser.add_argument("--fail-on", choices=("never", "warning"), default="never",
                        help="With warning, stop on unseen elements/compositions, range excursions or missing sources.")


def run(args):
    report = coverage_report(args.index, against=args.against, output=args.output,
                             max_examples=args.max_examples, fail_on=args.fail_on)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if report["policy_failed"]:
        raise ValueError("Dataset coverage findings triggered --fail-on warning")
    return report
