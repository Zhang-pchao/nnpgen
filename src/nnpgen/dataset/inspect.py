"""CLI for inspecting and indexing DPData/NPY dataset roots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from ..utils import write_new_json
from .manifest import manifest_rows, inspect_roots, write_manifest


def add_inspect_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--relative-paths", action="store_true", help="Store system paths relative to the TSV file.")
    parser.add_argument("--root", action="append", required=True, help="Dataset root or DPData group; repeat for multiple roots.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON inspection report.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional TSV manifest generated from valid groups.")
    parser.add_argument("--block", default="", help="Block name written to the optional manifest.")
    parser.add_argument("--label", default="", help="Provenance label written to the optional manifest.")


def run_inspect(args: argparse.Namespace) -> Dict[str, Any]:
    if getattr(args, "relative_paths", False) and not args.manifest:
        raise ValueError("--relative-paths requires --manifest")
    targets = [Path(value).expanduser() for value in (args.output, args.manifest) if value]
    for path in targets:
        if path.is_symlink() or path.exists():
            raise FileExistsError(f"choose a new report or manifest path: {path}")
    if len(targets) == 2:
        first, second = (p.resolve() for p in targets)
        if first.is_relative_to(second) or second.is_relative_to(first):
            raise ValueError("report and manifest must have independent paths")
    report = inspect_roots([Path(value) for value in args.root])
    if args.manifest and report["valid"]:
        rows = manifest_rows(report, block=str(args.block), label=str(args.label))
        write_manifest(args.manifest, rows, relative_paths=getattr(args, "relative_paths", False))
        report["manifest"] = str(Path(args.manifest).expanduser().resolve())
        report["manifest_rows"] = len(rows)
    if args.output:
        write_new_json(Path(args.output).expanduser(), report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["valid"]:
        raise ValueError("dataset inspection failed: " + "; ".join(report["errors"]))
    return report


def add_manifest_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--relative-paths", action="store_true", help="Store system paths relative to the TSV file.")
    parser.add_argument("--root", action="append", required=True, help="Dataset root or DPData group; repeat for multiple roots.")
    parser.add_argument("--output", type=Path, required=True, help="Output TSV manifest.")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON inspection report.")
    parser.add_argument("--block", default="", help="Block name; defaults to each root directory name.")
    parser.add_argument("--label", default="", help="Provenance label written to every row.")


def run_build_manifest(args: argparse.Namespace) -> Dict[str, Any]:
    return run_inspect(argparse.Namespace(
        root=args.root, manifest=args.output, output=args.report, block=args.block,
        label=args.label, relative_paths=getattr(args, "relative_paths", False),
    ))


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect and index Deep Potential NPY datasets.")
    add_inspect_arguments(parser)
    run_inspect(parser.parse_args(argv))


if __name__ == "__main__":
    main()
