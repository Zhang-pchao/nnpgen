"""Small offline round trip through the public dataset APIs."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .dataset.coverage import coverage_report
from .dataset.temporal import temporal_report
from .dataset.manifest import build_manifest_rows, write_manifest
from .dataset.lmdb import convert_npy_to_lmdb, validate_lmdb, compare_npy_lmdb
from .dataset.partition import partition
from .dataset.provenance import build_index, write_sources
from .dataset.quality import quality_report
from .dataset.verify_partition import verify_partition
from .utils import write_new_json


def run_demo(root: Path):
    import numpy as np

    source = root / "source"
    # Use different local type orders and atom counts to exercise remapping.
    for name, symbols, types in (("first", "O H", "0 1 1"), ("second", "H O", "0 0")):
        group = source / name
        folder = group / "set.000"
        folder.mkdir(parents=True)
        (group / "type_map.raw").write_text(symbols + "\n", encoding="utf-8")
        (group / "type.raw").write_text(types + "\n", encoding="utf-8")
        coords = np.arange(2 * len(types.split()) * 3, dtype=float).reshape(2, -1) / 10
        np.save(folder / "coord.npy", coords)
        np.save(folder / "box.npy", np.tile(5 * np.eye(3), (2, 1, 1)))
        np.save(folder / "force.npy", -coords)
        np.save(folder / "energy.npy", (coords**2).sum(axis=1) / 2)

    write_sources(source / "sources.tsv", (
        dict(system=name, set="set.000", frame=i, source_id=f"synthetic-{name}", source_frame=i,
             group=name, metadata={"generator": "nnpgen.demo"})
        for name in ("first", "second") for i in range(2)
    ), as_child=False)
    index = build_index(source, root / "index.json", metadata={"synthetic": True})
    qa = quality_report(index.path, output=root / "quality.json")
    split = root / "partition"
    plan = partition(index.path, split, strategy="group", test_ratio=0.5, dry_run=True)
    partition(index.path, split, strategy="group", test_ratio=0.5, expect_mapping=plan["mapping_sha256"])
    verified = verify_partition(index.path, split, expect_mapping=plan["mapping_sha256"])
    cross = quality_report(split / "test-index.json", against=split / "train-index.json",
                           output=root / "overlap.json", fail_on="warning")
    if qa["status"] != "PASS" or cross["status"] != "PASS":
        raise ValueError("Synthetic quality or overlap checks failed")

    # The split deliberately holds out a composition. Check that coverage and
    # short-series diagnostics remain distinct from the round-trip result.
    coverage = coverage_report(split / "test-index.json", against=split / "train-index.json",
                               output=root / "coverage.json")
    temporal = temporal_report(index.path, output=root / "temporal.json")
    if coverage["findings"]["unseen_composition"]["count"] != 2 or temporal["status"] != "UNVERIFIED":
        raise ValueError("Unexpected diagnostic results for the short synthetic series")

    rows, report = build_manifest_rows([source], label="synthetic")
    write_new_json(root / "inspection.json", report)
    manifest = root / "systems.tsv"
    write_manifest(manifest, rows, relative_paths=True)
    database = root / "data.lmdb"
    convert_npy_to_lmdb(manifest, database, root / "conversion.json", type_map="H,O")
    validation = validate_lmdb(database, full=True)
    write_new_json(root / "validation.json", validation)
    comparison = compare_npy_lmdb(manifest, database, root / "comparison.json")
    if not validation["valid"] or not comparison["valid"]:
        raise ValueError(f"round trip failed: {validation['errors']} {comparison['errors']}")
    return {
        "status": "PASS", "synthetic": True, "systems": report["systems"],
        "expected_diagnostics": {"held_out_composition": coverage["status"],
                                 "short_series_correlation": temporal["status"]},
        "dataset_id": index.dataset_id, "quality": qa["status"], "overlap_check": cross["status"],
        "partition_verified": verified["verified"], "train_frames": verified["frames_train"],
        "test_frames": verified["frames_test"],
        "frames": report["frames"], "frames_checked": validation["checked_frames"],
        "frames_compared": comparison["frames_compared"],
        "max_abs_difference": comparison["max_abs_difference"],
    }


def main(argv):
    parser = argparse.ArgumentParser(
        prog="nnpgen demo",
        description="Audit, partition and round-trip synthetic data offline. Requires the lmdb extra.",
    )
    parser.add_argument("--output", type=Path, help="Keep all inputs and reports in a new directory.")
    args = parser.parse_args(argv)
    from .doctor import diagnose, install_hint

    if not diagnose()["capabilities"]["lmdb"]["available"]:
        parser.error(install_hint("lmdb"))
    if args.output is None:
        with tempfile.TemporaryDirectory(prefix="nnpgen-demo-") as directory:
            result = run_demo(Path(directory))
        result["output"] = None
    else:
        path = args.output.expanduser()
        path.mkdir(parents=True, exist_ok=False)
        result = run_demo(path)
        result["output"] = str(path.resolve())
    print(json.dumps(result, indent=2, sort_keys=True))
