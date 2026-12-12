"""Plan and write deterministic per-set splits for fixed-type Deep Potential data."""

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from contextlib import ExitStack
from pathlib import Path

from ..config import DEFAULT_REMOTE_HOST, RUN_ROOT


def _split_indices(n, ratio, seed):
    import numpy as np

    if n < 2 or not 0 < ratio < 1:
        raise ValueError("need at least two frames per set and 0 < test-ratio < 1")
    count = max(1, min(n - 1, round(n * ratio)))
    indices = np.random.RandomState(seed % (2**32 - 1)).permutation(n)
    return np.sort(indices[count:]), np.sort(indices[:count])


def _plan_set(group, folder, test_ratio, base_seed, seed_key):
    from .manifest import OPTIONAL_ARRAYS, REQUIRED_ARRAYS, _read_type_metadata, _validate_set_arrays

    fields = {p.stem for p in folder.glob("*.npy")}
    extra = fields.difference(REQUIRED_ARRAYS + OPTIONAL_ARRAYS)
    if extra:
        raise ValueError(f"unsupported NPY fields in {folder}: {sorted(extra)}")
    extra_raw = {p.stem for p in group.glob("*.raw")}.difference(fields, {"type", "type_map"})
    if extra_raw:
        raise ValueError(f"unsupported RAW fields in {group}: {sorted(extra_raw)}")
    if (group / "nopbc").exists():
        raise ValueError(f"nonperiodic systems are not supported: {group}")
    types = _read_type_metadata(group)
    if not types["natoms"]:
        raise ValueError(f"empty atom types: {group}")
    info = _validate_set_arrays(folder, types["natoms"])
    if any(info["nonfinite"].values()):
        raise ValueError(f"non-finite data in {folder}")
    # Retain the previous deterministic split for a given relative key.
    seed = base_seed + int(hashlib.md5(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    train, test = _split_indices(info["frames"], test_ratio, seed)
    return {
        "group": str(group),
        "set_dir": str(folder),
        "fields": sorted(fields),
        "frames_total": info["frames"],
        "frames_train": len(train),
        "frames_test": len(test),
        "test_indices": test.tolist(),
        "seed": seed,
    }


def _save_group_split(src_group_root, src_set_dir, train_group_root, test_group_root,
                      test_ratio, base_seed, write_train=True, seed_key=None, plan=None):
    import numpy as np

    if plan is None:
        plan = _plan_set(src_group_root, src_set_dir, test_ratio, base_seed,
                         str(seed_key if seed_key is not None else src_group_root.name))
    test = np.asarray(plan["test_indices"], dtype=int)
    sides = [(test_group_root, test)]
    if write_train:
        train = np.ones(plan["frames_total"], dtype=bool)
        train[test] = False
        sides.append((train_group_root, train))

    for group, index in sides:
        dest = group / src_set_dir.name
        dest.mkdir(parents=True)
        for name in ("type.raw", "type_map.raw"):
            if not (group / name).exists():
                shutil.copy2(src_group_root / name, group / name)
        # Append in deterministic set order without loading all sets into memory.
        for name in plan["fields"]:
            array = np.load(src_set_dir / (name + ".npy"), mmap_mode="r")[index]
            np.save(dest / (name + ".npy"), array)
            with (group / (name + ".raw")).open("a", encoding="utf-8") as handle:
                np.savetxt(handle, array.reshape(len(array), -1))
    return plan


def _read_group_list(group_list_path, local_source_root):
    """Read source and relative output paths from a one- or two-column TSV."""
    rows = []
    for line in Path(group_list_path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = [value.strip() for value in line.split("\t")]
        if len(fields) > 2 or not all(fields):
            raise ValueError(f"invalid group-list row: {line!r}")
        source = Path(local_source_root) / Path(fields[0]).expanduser()
        output = Path(fields[1]) if len(fields) == 2 else Path(source.name)
        if output.is_absolute() or ".." in output.parts:
            raise ValueError(f"group-list output path must be relative: {output}")
        rows.append((source, output))
    return rows


def _overlap(a, b):
    return a == b or a in b.parents or b in a.parents


def _check_paths(source, destinations, selections, clean):
    protected = [source] + [path.resolve() for path in selections]
    for i, path in enumerate(destinations):
        if path.is_symlink():
            raise ValueError(f"refusing symlink output: {path}")
        target = path.resolve()
        if any(_overlap(target, other) for other in protected):
            raise ValueError(f"source and output paths must not overlap: {path}")
        if any(_overlap(target, other.resolve()) for other in destinations[:i]):
            raise ValueError(f"train, test and summary paths must not overlap: {path}")
        if target in (Path.cwd(), Path.home()) or target in Path.cwd().parents or (target / ".git").exists():
            raise ValueError(f"refusing to replace a working directory or repository: {path}")
        if target.exists():
            if not clean:
                raise FileExistsError(f"output exists: {path}. Choose a new path or pass --clean-target to back it up.")
            if not (target.is_file() if i == len(destinations) - 1 else target.is_dir()):
                raise ValueError(f"unexpected output type: {path}")


def _plan(args, selections, destinations):
    from .manifest import discover_groups

    rows, seen, outputs = [], set(), set()
    stats = {}
    for root, prefix in selections:
        root = root.resolve()
        for group in discover_groups([root]):
            rel = group.relative_to(root)
            folders = sorted(p for p in group.glob("set.*") if p.is_dir())
            if not folders:
                raise ValueError(f"no set.* directories found under {group}")
            output = prefix / rel
            if group in seen:
                raise ValueError(f"duplicate source group: {group}")
            if any(_overlap(output, other) for other in outputs):
                raise ValueError(f"overlapping output groups: {output}")
            seen.add(group)
            outputs.add(output)
            dataset = output.parts[0] if output.parts else root.name
            totals = stats.setdefault(dataset, dict(dataset=dataset, groups=0, sets=0,
                                                      frames_total=0, frames_train=0, frames_test=0))
            totals["groups"] += 1
            previous = None
            for folder in folders:
                for item in (folder, group / "type.raw", group / "type_map.raw", *folder.glob("*.npy")):
                    if any(_overlap(item.resolve(), target.resolve()) for target in destinations):
                        raise ValueError(f"selected source and output paths overlap: {item}")
                row = _plan_set(group, folder, args.test_ratio, args.seed, (output / folder.name).as_posix())
                if previous is not None and previous != row["fields"]:
                    raise ValueError(f"inconsistent NPY fields across sets: {group}")
                previous = row["fields"]
                row.update(dataset=dataset, output_group=str(output),
                           relative_group=str(Path(*output.parts[1:])))
                rows.append(row)
                totals["sets"] += 1
                for key in ("frames_total", "frames_train", "frames_test"):
                    totals[key] += row[key]
    if not rows:
        raise ValueError("no selected dataset groups found")
    totals = {k: sum(s[k] for s in stats.values())
              for k in ("groups", "sets", "frames_total", "frames_train", "frames_test")}
    totals["datasets"] = len(stats)
    return dict(schema="nnpgen.split.v1", created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                local_source_root=str(args.source), remote_host=args.remote_host, remote_root=args.remote_root,
                train_root=str(args.train_root), test_root=str(args.test_root), summary_path=str(args.summary_path),
                group_list=str(args.group_list or ""), test_only=args.test_only, dry_run=args.dry_run,
                test_ratio=args.test_ratio, seed=args.seed, datasets=list(stats.values()), totals=totals,
                groups=rows, backups={})


def _sync_source(args):
    if args.dry_run:
        raise ValueError("--dry-run requires local input. Omit --sync-source to inspect a local dataset.")
    if not args.remote_host or not args.remote_root:
        raise ValueError("--sync-source requires --remote-host and --remote-root")
    if args.source.exists() or args.source.is_symlink():
        raise FileExistsError(f"--sync-source needs a fresh cache path: {args.source}")
    args.source.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.source.parent, prefix=".nnpgen-sync-") as tmp:
        cache = Path(tmp) / "input"
        cache.mkdir()
        subprocess.run(["rsync", "-az", "--safe-links", "--protect-args", "--exclude", "_nnpgen_tools",
                        "--", f"{args.remote_host}:{args.remote_root.rstrip('/')}/", str(cache) + "/"], check=True)
        cache.rename(args.source)


def _publish(staged, backups):
    moved, installed = {}, []
    try:
        for target, temporary in staged.items():
            if target.is_symlink():
                raise ValueError(f"refusing symlink output: {target}")
            if target.exists():
                if target not in backups:
                    raise FileExistsError(target)
                target.rename(backups[target])
                moved[target] = backups[target]
            temporary.rename(target)
            installed.append(target)
    except BaseException:
        # Each rename is local to one filesystem. Restore earlier destinations
        # if promotion of another directory or of the summary fails.
        for path in reversed(installed):
            path.rename(staged[path])
        for path, backup in moved.items():
            backup.rename(path)
        raise


def _write(args, destinations, report):
    with ExitStack() as stack:
        staged = {}
        for path in destinations:
            path.parent.mkdir(parents=True, exist_ok=True)
            work = stack.enter_context(tempfile.TemporaryDirectory(dir=path.parent, prefix=".nnpgen-split-"))
            staged[path] = Path(work) / "result"
        for row in report["groups"]:
            rel = Path(row["output_group"])
            _save_group_split(Path(row["group"]), Path(row["set_dir"]),
                              None if args.test_only else staged[args.train_root] / rel,
                              staged[args.test_root] / rel, args.test_ratio, args.seed,
                              write_train=not args.test_only, plan=row)
        backups = {}
        if args.clean_target:
            suffix = ".backup-" + uuid.uuid4().hex
            backups = {p: p.with_name(p.name + suffix) for p in destinations if p.exists()}
        report["backups"] = {str(k): str(v) for k, v in backups.items()}
        staged[args.summary_path].write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                             encoding="utf-8")
        _publish(staged, backups)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--remote-host", default=DEFAULT_REMOTE_HOST)
    parser.add_argument("--remote-root", default="")
    parser.add_argument("--source-root", "--local-source-root", dest="source", type=Path,
                        default=RUN_ROOT / "dp_source_cache", help="One DP system or tree of systems.")
    parser.add_argument("--train-root", type=Path, default=RUN_ROOT / "dp_train_data")
    parser.add_argument("--test-root", type=Path, default=RUN_ROOT / "dp_test_data")
    parser.add_argument("--test-ratio", type=float, default=0.05, help="Test fraction within each set.")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    parser.add_argument("--sync-source", action=argparse.BooleanOptionalAction, default=False,
                        help="Fetch with rsync into a fresh source cache before splitting.")
    parser.add_argument("--clean-target", action=argparse.BooleanOptionalAction, default=False,
                        help="Replace existing outputs only after staging. Retain sibling backups.")
    parser.add_argument("--group-list", type=Path, help="TSV with source group and optional relative output group.")
    parser.add_argument("--test-only", action="store_true", help="Write only test subsets.")
    parser.add_argument("--summary-path", type=Path, default=RUN_ROOT / "dp_train_test_split_summary.json",
                        help="JSON report including zero-based per-set test indices.")
    parser.add_argument("--dry-run", action="store_true", help="Validate local inputs and print JSON without writes.")
    args = parser.parse_args(argv)
    if not 0 < args.test_ratio < 1:
        raise ValueError("test-ratio must be between 0 and 1")
    for key in ("source", "train_root", "test_root", "summary_path", "group_list"):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).expanduser())
    destinations = ([] if args.test_only else [args.train_root]) + [args.test_root, args.summary_path]
    selections = _read_group_list(args.group_list, args.source) if args.group_list else [(args.source, Path("."))]
    protected = [root for root, _ in selections] + ([args.group_list] if args.group_list else [])
    _check_paths(args.source.resolve(), destinations, protected, args.clean_target)
    if args.sync_source:
        _sync_source(args)
    report = _plan(args, selections, destinations)
    if args.dry_run:
        print(json.dumps(report, indent=2, sort_keys=True))
        return
    _write(args, destinations, report)
    print(json.dumps(report["totals"], indent=2, sort_keys=True))
    print(f"[Saved] {args.summary_path}")


if __name__ == "__main__":
    main()
