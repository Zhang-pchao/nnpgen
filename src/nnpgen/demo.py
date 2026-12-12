"""Small offline round trip through the public dataset APIs."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .dataset.manifest import build_manifest_rows, write_manifest
from .dataset.lmdb import convert_npy_to_lmdb, validate_lmdb, compare_npy_lmdb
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
        "frames": report["frames"], "frames_checked": validation["checked_frames"],
        "frames_compared": comparison["frames_compared"],
        "max_abs_difference": comparison["max_abs_difference"],
    }


def main(argv):
    parser = argparse.ArgumentParser(
        prog="nnpgen demo",
        description="Inspect, convert, validate and compare synthetic data offline. Requires the lmdb extra.",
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
