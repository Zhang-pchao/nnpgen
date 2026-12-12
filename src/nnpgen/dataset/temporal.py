"""Lagged correlations and split proximity on declared source-frame numbers."""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from ..utils import write_new_json
from .provenance import iter_frames, load_index
from .quality import POLICIES, _identity, _location


SCHEMA = "nnpgen.temporal.v1"
OBSERVABLES = ("energy_per_atom", "max_force_norm")


def _collect(index, measure, limit):
    """Keep sparse integer coordinates and two scalar values per measured row."""
    import numpy as np

    sources = defaultdict(list)
    missing = {"count": 0, "examples": []}
    records = iter_frames(index) if measure else ((row, None) for row in index.rows)
    for row, arrays in records:
        source, time = row["source_id"], row["source_frame"]
        if not source or time is None:
            missing["count"] += 1
            if len(missing["examples"]) < limit:
                missing["examples"].append(_location(row))
            continue
        values = None
        if measure:
            energy = float(arrays["energy"]) / row["natoms"]
            force = float(np.hypot.reduce(np.asarray(arrays["force"], dtype=float), axis=1).max())
            if not math.isfinite(energy) or not math.isfinite(force):
                raise ValueError(f"Nonfinite temporal observable at {_location(row)}")
            values = (energy, force)
        sources[source].append((time, row, values))

    ambiguous = {"times": 0, "frames": 0, "examples": []}
    for source, rows in sorted(sources.items()):
        rows.sort(key=lambda item: item[0])
        for time, count in Counter(t for t, _, _ in rows).items():
            if count > 1:
                ambiguous["times"] += 1
                ambiguous["frames"] += count
                if len(ambiguous["examples"]) < limit:
                    ambiguous["examples"].append(dict(source_id=source, source_frame=time, frames=count))
    if sum(map(len, sources.values())) + missing["count"] != len(index.rows):
        raise ValueError("Frame traversal did not match the verified index")
    coverage = {"sources": len(sources), "missing": missing, "ambiguous": ambiguous}
    return sources, coverage


def _pearson(x, y):
    """Scale before centering so products cannot overflow on large finite data."""
    import numpy as np

    def unit(values):
        scaled = values / np.max(np.abs(values))
        centered = scaled - scaled[0]
        centered -= centered.mean()
        return centered / np.sqrt(np.sum(centered * centered))

    if x.min() == x.max() or y.min() == y.max():
        return None
    return float(np.clip(np.sum(unit(x) * unit(y)), -1.0, 1.0))


def _series(source, records, lags):
    import numpy as np

    counts = Counter(t for t, _, _ in records)
    unique = {t: values for t, _, values in records if counts[t] == 1}
    compositions = {tuple(map(tuple, row["composition_key"])) for _, row, _ in records}
    results = []
    for lag in lags:
        pairs = np.asarray([(v, unique[t + lag]) for t, v in unique.items() if t + lag in unique])
        item = {"lag": lag, "pairs": len(pairs), "undefined": {}}
        for col, field in enumerate(OBSERVABLES):
            item[field] = None
            if len(compositions) > 1:
                item["undefined"][field] = "mixed_composition"
            elif len(pairs) < 2:
                item["undefined"][field] = "insufficient_pairs"
            else:
                item[field] = _pearson(pairs[:, 0, col], pairs[:, 1, col])
                if item[field] is None:
                    item["undefined"][field] = "constant_endpoint"
        results.append(item)
    return dict(source_id=source, frames=len(records), unique_frames=len(unique),
                composition_count=len(compositions), lags=results)


def _witness(source, first, second):
    return dict(source_id=source, lag=abs(first[0] - second[0]),
                index=dict(_location(first[1]), source_frame=first[0]),
                against=dict(_location(second[1]), source_frame=second[0]))


def _cross(primary, other, guard, limit, incomplete):
    """Count pairs by range bounds, including all rows at repeated timestamps."""
    shared = sorted(primary.keys() & other.keys())
    minimum, closest = None, None
    pairs = exact = first_count = second_count = 0
    examples = []
    for source in shared:
        refs = other[source]
        times = [t for t, _, _ in refs]
        multiplicities = Counter(times)
        end = 0
        for record in primary[source]:
            time = record[0]
            pos = bisect_left(times, time)
            nearest = min(refs[max(0, pos - 1):pos + 1], key=lambda item: abs(item[0] - time))
            lag = abs(nearest[0] - time)
            if minimum is None or lag < minimum:
                minimum = lag
                if limit:
                    closest = _witness(source, record, nearest)
            if lag > guard:
                continue
            lo, hi = bisect_left(times, time - guard), bisect_right(times, time + guard)
            pairs += hi - lo
            exact += multiplicities[time]
            first_count += 1
            # Union sorted reference intervals to count each affected row once.
            second_count += hi - max(lo, end)
            end = hi
            if len(examples) < limit:
                examples.append(_witness(source, record, nearest))
    return {
        "status": "FAIL" if pairs else "UNVERIFIED" if incomplete else "PASS",
        "guard_frames": guard, "shared_sources": len(shared), "minimum_lag": minimum,
        "closest": closest, "exact_pairs": exact, "pairs_within_guard": pairs,
        "index_frames_within_guard": first_count, "against_frames_within_guard": second_count,
        "examples": examples,
    }


def temporal_report(index, *, against=None, lags=(1,), guard_frames=None, max_examples=5,
                    output=None, fail_on="error"):
    """Verify inputs and report exact-lag Pearson correlations and optional proximity."""
    lags = list(lags)
    if not lags or any(type(k) is not int or k <= 0 for k in lags) or len(set(lags)) != len(lags):
        raise ValueError("--lags requires distinct positive integer frame differences")
    if guard_frames is not None:
        if against is None or type(guard_frames) is not int or guard_frames < 0:
            raise ValueError("--guard-frames requires --against and a nonnegative integer")
    if type(max_examples) is not int or max_examples < 0 or fail_on not in POLICIES:
        raise ValueError("Expected nonnegative --max-examples and a valid --fail-on policy")

    primary = load_index(index)
    reference = load_index(against) if against is not None else None
    if output is not None:
        output = Path(output).expanduser()
        if output.is_symlink() or output.exists():
            raise FileExistsError(f"Choose a new report path: {output}")
        output = output.resolve()
        if any(obj and output.is_relative_to(obj.root) for obj in (primary, reference)):
            raise ValueError("Write the temporal report outside the dataset roots")

    sources, coverage = _collect(primary, True, max_examples)
    provenance = {"index": coverage}
    series = [_series(source, rows, lags) for source, rows in sorted(sources.items())]
    cross = None
    if reference is not None:
        refs, provenance["against"] = _collect(reference, False, max_examples)
        missing = any(side["missing"]["count"] for side in provenance.values())
        cross = _cross(sources, refs, guard_frames or 0, max_examples, missing)
    primary.check_unchanged()
    if reference is not None:
        reference.check_unchanged()

    unverified = any(side["missing"]["count"] or side["ambiguous"]["times"] for side in provenance.values())
    unverified |= any(item["undefined"] for entry in series for item in entry["lags"])
    weak = any(item["pairs"] == 2 for entry in series for item in entry["lags"])
    errors = cross is not None and cross["status"] == "FAIL"
    status = "FAIL" if errors else "UNVERIFIED" if unverified else "WARN" if weak else "PASS"
    report = {
        "schema": SCHEMA, "index": _identity(primary), "against": _identity(reference) if reference else None,
        "status": status, "fail_on": fail_on,
        "policy_failed": (errors and fail_on == "error") or (status != "PASS" and fail_on == "warning"),
        "lags": lags, "max_examples": max_examples, "provenance_coverage": provenance,
        "series": series, "cross": cross,
        "scope": {
            "lags": "Original source_frame differences, independent of file order. No time-unit inference.",
            "series": "Primary only. Pearson correlation over unique endpoint pairs within each source_id.",
            "cross": "All row pairs with equal source_id and absolute frame difference <= guard, including repeats.",
            "limits": "No physical acceptance or independence test. Two pairs always give unit absolute correlation.",
        },
    }
    if output is not None:
        write_new_json(output, report)
    return report


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--index", type=Path, required=True, help="Primary frame index for lagged correlations.")
    parser.add_argument("--against", type=Path, help="Reference frame index for cross-set proximity checks.")
    parser.add_argument("--lags", type=int, nargs="+", default=[1], help="Distinct positive source-frame lags (default: 1).")
    parser.add_argument("--guard-frames", type=int, help="Inclusive cross-set distance in source frames (default: 0).")
    parser.add_argument("--max-examples", type=int, default=5, help="Bound examples per finding. Use 0 for counts only.")
    parser.add_argument("--output", type=Path, help="New JSON report outside both datasets.")
    parser.add_argument("--fail-on", choices=POLICIES, default="error",
                        help="Exit nonzero on guard violations, any non-PASS status, or never for findings.")


def run(args):
    report = temporal_report(**vars(args))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if report["policy_failed"]:
        raise ValueError(f"Temporal findings triggered --fail-on {args.fail_on}")
    return report
