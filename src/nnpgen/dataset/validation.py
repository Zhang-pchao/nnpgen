"""Integrity checks for Deep Potential RAW/NPY datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..utils import write_new_json


ARRAY_FILES = ("energy", "box", "coord", "force", "virial")


def composition_key(group: Mapping[str, Any]) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
    """Return a stable identity independent of generated group directory names."""

    return tuple(str(value) for value in group.get("elements", [])), tuple(int(value) for value in group.get("counts", []))


def _count(record, key, default=0):
    value = record.get(key, default)
    if type(value) is not int or value < 0:
        raise ValueError(f"{key} must be a nonnegative integer")
    return value


def _validate_pair(folder, name, frames, width):
    """Read one RAW row at a time and compare it with the converter's NPY data."""
    import numpy as np

    raw = folder / (name + ".raw")
    path = folder / "set.000" / (name + ".npy")
    if not raw.is_file() or not path.is_file():
        raise ValueError(f"missing {name}.raw or set.000/{name}.npy")
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(data, np.ndarray) or not data.ndim or len(data) != frames:
        raise ValueError(f"{name}.npy frame count mismatch")
    if data.shape != (frames, width) and not (name == "energy" and data.shape == (frames,)):
        raise ValueError(f"{name}.npy shape mismatch")
    if data.dtype.kind not in "fiu":
        raise ValueError(f"{name}.npy requires real numbers")
    count = 0
    with raw.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            if count >= frames:
                raise ValueError(f"{name}.raw frame count mismatch")
            values = np.asarray(line.split(), dtype=float)
            if len(values) != width or not np.isfinite(values).all():
                raise ValueError(f"invalid {name}.raw at frame {count}")
            if not np.array_equal(values, data[count].reshape(-1)):
                raise ValueError(f"{name}.raw and {name}.npy differ at frame {count}")
            count += 1
    if count != frames:
        raise ValueError(f"{name}.raw frame count mismatch")


def _validate_summary(root, summary):
    from .manifest import _read_type_metadata, discover_groups

    if not isinstance(summary, dict):
        raise ValueError("expected an object")
    groups = summary.get("groups", [summary] if "elements" in summary else [])
    if not isinstance(groups, list) or not groups:
        raise ValueError("expected at least one group")
    errors = []
    if _count(summary, "frames_skipped") or _count(summary, "frames_skipped_invalid_poscar"):
        errors.append("converter skipped OUTCAR or POSCAR frames")

    reports = []
    total = 0
    seen = set()
    directories = set()
    for index, group in enumerate(groups, start=1):
        if not isinstance(group, dict):
            raise ValueError(f"group {index} must be an object")
        elements, counts = group.get("elements"), group.get("counts")
        if (not isinstance(elements, list) or not isinstance(counts, list) or not elements
                or len(elements) != len(counts)
                or not all(isinstance(e, str) and e.strip() for e in elements)
                or len(set(elements)) != len(elements)
                or not all(type(n) is int and n > 0 for n in counts)):
            raise ValueError(f"group {index} has invalid composition")
        key = composition_key(group)
        if key in seen:
            raise ValueError(f"duplicate composition: {key}")
        seen.add(key)
        # Use basenames so that validated archives remain relocatable.
        folder = root
        if len(groups) > 1:
            name = Path(str(group.get("output_dir", ""))).name
            if not name or name == ".." or (root / name).is_symlink():
                raise ValueError(f"group {index} has invalid output_dir")
            folder = root / name
        if folder in directories:
            raise ValueError(f"duplicate group directory: {folder}")
        directories.add(folder)

        frames = _count(group, "frames_converted")
        total += frames
        issues = []
        if not frames or _count(group, "frames_selected", frames) != frames or _count(group, "frames_skipped"):
            issues.append("selected/converted frame counts do not match")
        atoms = sum(counts)
        if _count(group, "natoms", atoms) != atoms:
            issues.append("atom count mismatch")
        if any(p.is_dir() and p.name != "set.000" for p in folder.glob("set.*")):
            issues.append("unexpected sets outside converter set.000")
        for name in ARRAY_FILES:
            width = {"energy": 1, "box": 9, "virial": 9}.get(name, atoms * 3)
            try:
                _validate_pair(folder, name, frames, width)
            except (OSError, ValueError, EOFError) as exc:
                issues.append(f"cannot validate {name}: {exc}")

        try:
            metadata = _read_type_metadata(folder)
            names = metadata["type_map"]
            if (metadata["natoms"] != atoms or names != group.get("type_order", names)
                    or names != summary.get("type_order", names)):
                issues.append("type metadata mismatch")
            else:
                expected = [name for name, n in zip(elements, counts) for _ in range(n)]
                if [names[i] for i in metadata["types"]] != expected:
                    issues.append("type.raw does not match POSCAR species order and counts")
        except (OSError, ValueError) as exc:
            issues.append(f"cannot read type metadata: {exc}")
        errors.extend(f"group {index}: {issue}" for issue in issues)
        reports.append({"composition": [elements, counts], "directory": str(folder),
                        "frames": frames, "valid": not issues})

    if not errors and directories != set(discover_groups([root])):
        errors.append("converter summary does not cover all dataset groups")
    if _count(summary, "frames_converted", total) != total or _count(summary, "frames_selected", total) != total:
        errors.append("top-level frame count mismatch")
    if _count(summary, "group_count", len(groups)) != len(groups):
        errors.append("top-level group count mismatch")
    return {"valid": not errors, "root": str(root), "errors": errors, "frames": total, "groups": reports}


def validate_dp_dataset(root: Path) -> Dict[str, Any]:
    """Validate VASP converter summaries, RAW and NPY values, and type metadata."""
    root = Path(root).expanduser().resolve()
    path = root / "convert_summary.json"
    try:
        if not path.is_file():
            raise ValueError("missing convert_summary.json")
        return _validate_summary(root, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        return {"valid": False, "root": str(root), "errors": [f"invalid convert_summary.json: {exc}"],
                "frames": 0, "groups": []}


def require_valid_dp_dataset(root: Path) -> Dict[str, Any]:
    report = validate_dp_dataset(root)
    if not report["valid"]:
        raise ValueError("DP dataset validation failed: {0}".format("; ".join(report["errors"])))
    return report


def add_validation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-root", type=Path, required=True, help="DP dataset root to validate.")
    parser.add_argument("--output", type=Path, default=None, help="New JSON report path (existing files are preserved).")


def run_validation(args: argparse.Namespace) -> Dict[str, Any]:
    report = validate_dp_dataset(args.dataset_root)
    if args.output:
        write_new_json(args.output.expanduser(), report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["valid"]:
        raise ValueError("DP dataset validation failed")
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Validate VASP converter RAW, set.000 NPY, type metadata and convert_summary.json.")
    add_validation_arguments(parser)
    run_validation(parser.parse_args(argv))


if __name__ == "__main__":
    main()
