"""Recompute split membership and verify each published frame against its parent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .partition import STRATEGIES, _check_side, _mapping, _plan
from .provenance import _canonical, _file_hash, _object, load_index


def _verify_side(folder, side, original, sets):
    path = folder / f"{side}-index.json"
    child = load_index(path)
    root = folder / side
    if (child.root != root or child.sources != root / "sources.tsv"
            or _canonical(child.metadata) != _canonical(original.metadata)):
        raise ValueError(f"Unexpected {side} dataset location or metadata")
    return _check_side(side, child, sets)


def verify_partition(index, directory, *, expect_mapping=None):
    parent = load_index(index)
    folder = Path(directory).expanduser().resolve(strict=True)
    report = _object((folder / "report.json").read_bytes(), "partition report")
    strategy, seed, ratio, size = (report.get(key) for key in (
        "strategy", "seed", "requested_test_ratio", "block_size"))
    if (strategy not in STRATEGIES or type(seed) is not int or type(ratio) not in (int, float)
            or not 0 < ratio < 1 or (strategy == "block" and (type(size) is not int or size <= 0))
            or (strategy != "block" and size is not None)):
        raise ValueError("Invalid partition parameters")
    sets, expected = _plan(parent, strategy, size, seed, ratio,
                           guard_frames=report.get("guard_frames"), screening=report.get("screening"))
    digest = _mapping(parent, sets)
    if digest != _file_hash(folder / "mapping.jsonl") or (expect_mapping is not None and digest != expect_mapping):
        raise ValueError("Partition mapping differs from the expected assignments")
    splits = {side: _verify_side(folder, side, parent, members) for side, members in sets.items()}
    expected.update(splits=splits, dry_run=False, verified=True, mapping_sha256=digest)
    if _canonical(expected) != _canonical(report):
        raise ValueError("Partition report differs from verified sources, outputs or settings")
    parent.check_unchanged()
    return expected


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--index", type=Path, required=True, help="Original parent index.")
    parser.add_argument("--partition", type=Path, required=True, help="Published partition directory.")
    parser.add_argument("--expect-mapping", help="Also require this mapping SHA-256, e.g. from a dry run.")


def run(args):
    report = verify_partition(args.index, args.partition, expect_mapping=args.expect_mapping)
    print(json.dumps(report, indent=2, sort_keys=True))
    return report
