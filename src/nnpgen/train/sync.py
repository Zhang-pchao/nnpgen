"""Configurable dataset sync helper for fine-tuning workflows."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path, PurePosixPath
from typing import List


def _run(cmd: List[str], dry_run: bool) -> None:
    print(shlex.join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def _remote_target(host: str, path: str) -> str:
    return f"{host}:{path}" if host else path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sync DP train/test data and optional fine-tuning assets")
    parser.add_argument("--train-source", required=True, help="Local train dataset root")
    parser.add_argument("--test-source", required=True, help="Local test dataset root")
    parser.add_argument("--target-root", required=True, help="Dedicated target directory on the local or remote machine")
    parser.add_argument("--target-host", default="", help="Optional SSH host for remote rsync target")
    parser.add_argument("--model", default="", help="Optional model checkpoint to sync")
    parser.add_argument("--input-json", default="", help="Optional fine-tuning input JSON to sync")
    parser.add_argument("--delete", action="store_true", help="Delete stale files in train/test target directories")
    parser.add_argument("--dry-run", action="store_true", help="Print the transfer plan without contacting the target")
    return parser


def _overlap(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def run(args: argparse.Namespace) -> None:
    host = args.target_host
    if host and not re.fullmatch(r"(?:[\w.][\w.-]*@)?[\w.][\w.-]*", host):
        raise ValueError("Invalid SSH host. Use an SSH alias or user@host")
    root = PurePosixPath(str(args.target_root))
    if not str(args.target_root).strip() or not root.name or ".." in root.parts or ":" in str(root):
        raise ValueError("Specify a dedicated target directory without parent traversal")
    target_root = str(root) if host else str(Path(root).expanduser().resolve())
    sources = []
    for name, raw in (("train_data", args.train_source), ("test_data", args.test_source)):
        source = Path(raw).expanduser().resolve()
        if not str(raw).strip() or not source.name or not source.is_dir():
            raise ValueError(f"Invalid {name} source directory: {source}")
        if args.delete and not any(source.iterdir()):
            raise ValueError(f"Refusing --delete with empty source: {source}")
        sources.append((name, source, True))
    if _overlap(sources[0][1], sources[1][1]):
        raise ValueError("Training and test source directories overlap")
    for name, raw in (("model", args.model), ("finetune", args.input_json)):
        if raw:
            source = Path(raw).expanduser().resolve()
            if not source.is_file():
                raise FileNotFoundError(f"Missing {name} input: {source}")
            sources.append((name, source, False))

    if not host:
        target = Path(target_root)
        if not target.name or (target.exists() and not target.is_dir()):
            raise ValueError(f"Invalid local target directory: {target}")
        for name, _, _ in sources:
            destination = target / name
            if destination.is_symlink() or any(_overlap(destination, src) for _, src, _ in sources):
                raise ValueError(f"Unsafe local transfer destination: {destination}")
        if not args.dry_run:
            target.mkdir(parents=True, exist_ok=True)
    else:
        _run(["ssh", host, "mkdir -p -- " + shlex.quote(target_root)], dry_run=args.dry_run)

    for name, source, is_dataset in sources:
        target_path = f"{target_root}/{name}/"
        cmd = ["rsync", "-az"]
        if args.delete and is_dataset:
            cmd.append("--delete")
        if host:
            cmd.append("--protect-args")
        cmd += ["--", str(source) + ("/" if is_dataset else ""), _remote_target(host, target_path)]
        _run(cmd, dry_run=args.dry_run)

    manifest = {
        "schema_version": "nnpgen.sync.v1",
        "dry_run": args.dry_run,
        "target_host": host,
        "target_root": target_root,
        "train_target": f"{target_root}/train_data",
        "test_target": f"{target_root}/test_data",
        "model_synced": bool(args.model) and not args.dry_run,
        "input_json_synced": bool(args.input_json) and not args.dry_run,
    }
    print(json.dumps(manifest, indent=2, sort_keys=True))


def main() -> None:
    parser = build_parser()
    run(parser.parse_args())


if __name__ == "__main__":
    main()
