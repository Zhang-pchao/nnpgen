"""Convert converged ABACUS single-point outputs to Deep Potential NPY data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .abacus import AbacusFrame, AbacusParseError, find_atom_order, parse_abacus_log, restore_source_order


def _unique_in_order(values: Sequence[str]) -> List[str]:
    result: List[str] = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


def _write_tsv(path: Path, rows: List[Dict[str, object]], columns: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def convert_abacus_logs(
    input_root: Path,
    output_root: Path,
    log_glob: str = "**/running_scf.log",
    atom_order_name: Optional[str] = "atom-order.tsv",
    type_map: Optional[Sequence[str]] = None,
    require_all_converged: bool = False,
) -> Dict[str, object]:
    """Convert final complete labels and record every selected or skipped log.

    The mapping name is a filename, and automatic search stops at input_root.
    Supply the common parent as input_root and narrow log_glob to include a
    mapping stored above the log directory. The optional mapping and selected
    logs must resolve beneath that common parent for portable verification.
    """

    import numpy as np

    input_root = Path(input_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    if not input_root.is_dir():
        raise ValueError("input root is not a directory: {0}".format(input_root))
    if output_root.exists():
        raise FileExistsError("output root already exists: {0}".format(output_root))
    if not log_glob or Path(log_glob).is_absolute() or ".." in Path(log_glob).parts:
        raise ValueError("Use a relative log glob below the input root")
    if atom_order_name and (Path(atom_order_name).name != atom_order_name or atom_order_name == ".."):
        raise ValueError("Specify an atom order filename without a directory")
    logs = sorted(path for path in input_root.glob(log_glob) if path.is_file())
    if not logs:
        raise ValueError("no ABACUS logs matched {0!r} below {1}".format(log_glob, input_root))

    frames: List[AbacusFrame] = []
    sources: List[Dict[str, object]] = []
    records: List[Dict[str, object]] = []
    for path in logs:
        record: Dict[str, object] = {
            "source_log": str(path.relative_to(input_root)),
            "selected": False,
            "converged": False,
            "reason": "",
            "atom_order": "",
            "energy_eV": "",
        }
        try:
            actual = path.resolve()
            log_rel = actual.relative_to(input_root).as_posix()
            payload = actual.read_bytes()
            frame = parse_abacus_log(actual, require_converged=False, payload=payload)
            record["converged"] = frame.converged
            record["energy_eV"] = "{0:.16g}".format(frame.energy_ev)
            if not frame.converged:
                record["reason"] = "scf_not_converged"
            else:
                log_sha = hashlib.sha256(payload).hexdigest()
                metadata = {"log": {"path": log_rel, "sha256": log_sha}}
                mapping = find_atom_order(actual, atom_order_name, root=input_root) if atom_order_name else None
                if mapping is not None:
                    mapping = mapping.resolve()
                    mapping_rel = mapping.relative_to(input_root).as_posix()
                    mapping_bytes = mapping.read_bytes()
                    frame = restore_source_order(frame, mapping, payload=mapping_bytes)
                    record["atom_order"] = mapping_rel
                    metadata["atom_order"] = {
                        "path": mapping_rel,
                        "sha256": hashlib.sha256(mapping_bytes).hexdigest(),
                    }
                sources.append({
                    "system": ".",
                    "set": "set.000",
                    "frame": len(frames),
                    "source_id": "abacus:" + log_sha,
                    "source_frame": 0,
                    "group": "",
                    "metadata": json.dumps(metadata, sort_keys=True),
                })
                frames.append(frame)
                record["selected"] = True
                record["reason"] = "selected"
        except (AbacusParseError, OSError, ValueError) as exc:
            record["reason"] = "parse_error: {0}".format(exc)
        records.append(record)

    skipped = [record for record in records if not record["selected"]]
    if require_all_converged and skipped:
        raise ValueError(
            "{0} of {1} ABACUS logs were rejected; first reason: {2}".format(
                len(skipped), len(records), skipped[0]["reason"]
            )
        )
    if not frames:
        raise ValueError("no converged, complete ABACUS frames were found")

    natoms = frames[0].natoms
    element_order = frames[0].elements
    for frame in frames[1:]:
        if frame.natoms != natoms:
            raise ValueError("selected ABACUS frames have different atom counts")
        if frame.elements != element_order:
            raise ValueError("selected ABACUS frames have different atom orders")
    canonical_type_map = list(type_map) if type_map else _unique_in_order(element_order)
    if len(canonical_type_map) != len(set(canonical_type_map)):
        raise ValueError("type map must contain unique elements")
    unknown = sorted(set(element_order).difference(canonical_type_map))
    if unknown:
        raise ValueError("type map does not contain elements: {0}".format(", ".join(unknown)))
    type_indices = [canonical_type_map.index(element) for element in element_order]

    output_root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".{0}.stage.".format(output_root.name), dir=str(output_root.parent)))
    try:
        set_dir = stage / "set.000"
        set_dir.mkdir()
        np.save(set_dir / "energy.npy", np.asarray([frame.energy_ev for frame in frames], dtype=float))
        np.save(
            set_dir / "box.npy",
            np.asarray([frame.cell_angstrom for frame in frames], dtype=float).reshape(len(frames), 9),
        )
        np.save(
            set_dir / "coord.npy",
            np.asarray([frame.coordinates_angstrom for frame in frames], dtype=float).reshape(len(frames), natoms * 3),
        )
        np.save(
            set_dir / "force.npy",
            np.asarray([frame.forces_ev_per_angstrom for frame in frames], dtype=float).reshape(
                len(frames), natoms * 3
            ),
        )
        (stage / "type.raw").write_text("".join("{0}\n".format(value) for value in type_indices), encoding="utf-8")
        (stage / "type_map.raw").write_text(
            "".join("{0}\n".format(value) for value in canonical_type_map), encoding="utf-8"
        )
        _write_tsv(
            stage / "sources.tsv",
            sources,
            ("system", "set", "frame", "source_id", "source_frame", "group", "metadata"),
        )
        _write_tsv(
            stage / "source_frames.tsv",
            records,
            ("source_log", "selected", "converged", "reason", "atom_order", "energy_eV"),
        )
        summary: Dict[str, object] = {
            "schema": "nnpgen.abacus-npy.v1",
            "input_root": str(input_root),
            "output_root": str(output_root),
            "log_glob": log_glob,
            "sources": "sources.tsv",
            "logs_found": len(records),
            "frames_selected": len(frames),
            "frames_skipped": len(skipped),
            "require_all_converged": require_all_converged,
            "natoms": natoms,
            "type_map": canonical_type_map,
            "atom_order_restored_frames": sum(bool(record["atom_order"]) for record in records),
        }
        (stage / "abacus_conversion_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(str(stage), str(output_root))
    except Exception:
        shutil.rmtree(str(stage), ignore_errors=True)
        raise
    return summary


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input-root", type=Path, required=True, help="Root searched for ABACUS logs.")
    parser.add_argument("--output-root", type=Path, required=True, help="New DP NPY dataset directory.")
    parser.add_argument("--log-glob", default="**/running_scf.log", help="Glob below input root.")
    parser.add_argument(
        "--atom-order-name",
        default="atom-order.tsv",
        help="Optional filename searched next to each log and up to two parents within --input-root. "
             "For a shared mapping, set --input-root to the common parent and narrow --log-glob. "
             "Use an empty string to disable.",
    )
    parser.add_argument("--type-map", nargs="+", default=None, help="Canonical element names, for example H O.")
    parser.add_argument(
        "--require-all-converged",
        action="store_true",
        help="Fail without writing a dataset if any matched output is incomplete or unconverged.",
    )


def run(args: argparse.Namespace) -> Dict[str, object]:
    summary = convert_abacus_logs(
        input_root=args.input_root,
        output_root=args.output_root,
        log_glob=args.log_glob,
        atom_order_name=args.atom_order_name or None,
        type_map=args.type_map,
        require_all_converged=args.require_all_converged,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Convert converged ABACUS single-point energies and forces to DP NPY data."
    )
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
