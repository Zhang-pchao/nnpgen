"""Partition indexed Deep Potential systems without separating linked frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from .manifest import OPTIONAL_ARRAYS, REQUIRED_ARRAYS
from .provenance import _canonical, build_index, load_index, write_sources


STRATEGIES = ("system", "group", "source", "block", "random")


def _unit(row, strategy, block_size):
    if strategy == "system":
        return row["system"]
    if strategy == "group":
        if not row.get("group"):
            raise ValueError("--strategy group requires explicit group metadata for every frame")
        return row["group"]
    if strategy == "source":
        if not row.get("source_id"):
            raise ValueError("--strategy source requires source_id for every frame")
        return row["source_id"]
    if strategy == "block":
        frame = row.get("source_frame")
        if not row.get("source_id") or type(frame) is not int or frame < 0:
            raise ValueError("--strategy block requires source_id and a nonnegative integer source_frame for every frame")
        return row["source_id"], frame // block_size
    return row["frame_id"]


def _guard_links(index, guard_frames, screening):
    """Link adjacent timestamps transitively, then all requested structural neighbors."""
    if guard_frames is not None:
        if type(guard_frames) is not int or guard_frames < 0:
            raise ValueError("--guard-frames must be a nonnegative integer")
        if any(not r["source_id"] for r in index.rows):
            raise ValueError("--guard-frames requires source_id and source_frame for every frame")
        previous = None
        for row in sorted(index.rows, key=lambda r: (r["source_id"], r["source_frame"])):
            if (previous is not None and previous["source_id"] == row["source_id"]
                    and row["source_frame"] - previous["source_frame"] <= guard_frames):
                yield previous, row
            previous = row
    if screening is not None:
        from .similarity import structure_links

        yield from structure_links(index, screening["threshold_A"], screening["options"])


def _components(rows, strategy, block_size, extra_links=()):
    """Union strategy units linked by identical geometry or a declared source frame."""
    parents = {}
    sizes = Counter()
    geometries = {}
    sources = {}

    def find(unit):
        while parents[unit] != unit:
            parents[unit] = parents[parents[unit]]
            unit = parents[unit]
        return unit

    def link(first, second):
        a, b = find(first), find(second)
        if a != b:
            if sizes[a] < sizes[b]:
                a, b = b, a
            parents[b] = a
            sizes[a] += sizes.pop(b)

    declared = 0
    for row in rows:
        unit = _unit(row, strategy, block_size)
        parents.setdefault(unit, unit)
        sizes[find(unit)] += 1
        link(unit, geometries.setdefault(row["geometry_sha256"], unit))
        if row.get("source_id") and row.get("source_frame") is not None:
            source = row["source_id"], row["source_frame"]
            declared += 1
            link(unit, sources.setdefault(source, unit))

    for first, second in extra_links:
        link(_unit(first, strategy, block_size), _unit(second, strategy, block_size))

    if len(sizes) < 2:
        raise ValueError(f"Cannot partition {len(rows)} frames into nonempty train and test sets: "
                         f"strategy {strategy!r} and duplicate constraints leave {len(sizes)} independent components. "
                         "Supply more independent data or explicitly choose another strategy.")
    # Use a path-independent identity even when a component spans many systems.
    identity = {}
    for geometry, unit in geometries.items():
        root = find(unit)
        identity[root] = min(identity.get(root, geometry), geometry)
    components = {identity[root]: size for root, size in sizes.items()}
    assignment = {unit: identity[find(unit)] for unit in parents}
    stats = dict(units=len(parents), components=len(components),
                 duplicate_geometry_frames=len(rows) - len(geometries),
                 duplicate_source_frames=declared - len(sources))
    return components, assignment, stats


def _bundles(components, seed):
    # Group equally sized components in seeded order. Binary bundles preserve
    # every possible count while requiring just O(log n) bundles for n singles.
    by_size = defaultdict(list)
    for key in sorted(components, key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).digest()):
        by_size[components[key]].append(key)
    for size, keys in by_size.items():
        start, step = 0, 1
        while start < len(keys):
            bundle = keys[start:start + step]
            yield size * len(bundle), bundle
            start += step
            step *= 2


def _left_count(left, right, target):
    """Find a feasible sum for the left half without retaining DP history."""
    # Bit k on the left means k is attainable. On the right it means the
    # complement target-k is attainable. Free both bitsets before recursing.
    limit = (1 << (target + 1)) - 1
    forward, backward = 1, 1 << target
    for weight, _ in left:
        if weight <= target:
            forward |= (forward << weight) & limit
    for weight, _ in right:
        backward |= backward >> weight
    return (forward & backward).bit_length() - 1


def _recover(bundles, count, picked):
    if not count:
        return
    if len(bundles) == 1:
        picked.update(bundles[0][1])
        return
    mid = len(bundles) // 2
    left, right = bundles[:mid], bundles[mid:]
    first = _left_count(left, right, count)
    _recover(left, first, picked)
    _recover(right, count - first, picked)


def _test_components(components, seed, ratio):
    """Nearest feasible nonempty split, with linear auxiliary space."""
    total = sum(components.values())
    # Only the smaller side needs solving. Bit k denotes an attainable count.
    target = total * min(ratio, 1 - ratio)
    goal = max(1, min(total // 2, round(target)))
    limit = (1 << (total // 2 + 1)) - 1
    possible = 1
    bundles = []
    for weight, bundle in _bundles(components, seed):
        updated = (possible | (possible << weight)) & limit
        if updated != possible:
            bundles.append((weight, bundle))
            possible = updated
            if (possible >> goal) & 1:
                break

    # Exclude zero. With at least two components the smaller side is attainable.
    possible &= ~1
    pivot = int(target)
    lower = (possible & ((1 << (pivot + 1)) - 1)).bit_length() - 1
    above = possible >> (pivot + 1)
    choices = [lower] if lower > 0 else []
    if above:
        choices.append(pivot + (above & -above).bit_length())
    count = min(choices, key=lambda value: abs(value - target))
    picked = set()
    _recover(bundles, count, picked)
    return picked if ratio <= 0.5 else set(components).difference(picked)


def _plan(index, strategy, block_size, seed, test_ratio, *, guard_frames=None, screening=None):
    if screening is not None:
        from .similarity import options

        if (not isinstance(screening, dict) or set(screening) != {"threshold_A", "options"}
                or not isinstance(screening["options"], dict)):
            raise ValueError("Invalid partition screening options")
        threshold = screening.get("threshold_A")
        if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold < 0:
            raise ValueError("--similarity-threshold must be finite and nonnegative")
        spec = screening["options"]
        if set(spec) != {"descriptor", "neighbors", "bins"} or options(**spec) != spec:
            raise ValueError("Invalid descriptor parameters")
    links = _guard_links(index, guard_frames, screening)
    components, assignment, stats = _components(index.rows, strategy, block_size, links)
    test = _test_components(components, seed, test_ratio)
    partitions = {"train": defaultdict(list), "test": defaultdict(list)}
    groups = {"train": set(), "test": set()}
    sources = {"train": set(), "test": set()}
    for row in index.rows:
        side = "test" if assignment[_unit(row, strategy, block_size)] in test else "train"
        partitions[side][row["system"], row["set"]].append(row)
        if row.get("source_id"):
            sources[side].add(row["source_id"])
        if row.get("group"):
            groups[side].add(row["group"])
    held_out = sum(components[key] for key in test)
    report = {
        "schema": "nnpgen.partition.v1", "dataset_id": index.dataset_id, "index_sha256": index.sha256,
        "strategy": strategy, "block_size": block_size, "seed": seed,
        "requested_test_ratio": test_ratio, "achieved_test_ratio": held_out / len(index.rows),
        "frames_total": len(index.rows), "frames_train": len(index.rows) - held_out, "frames_test": held_out,
        "group_policy": "kept_together" if strategy == "group" else "reported_only",
        "groups_in_both_splits": len(groups["train"] & groups["test"]),
        "source_ids_in_both_splits": len(sources["train"] & sources["test"]),
        "frames_without_source": sum(not r["source_id"] for r in index.rows),
        "frames_without_group": sum(not r["group"] for r in index.rows),
        "constraints": ["geometry_sha256", "declared (source_id, source_frame)"],
        **stats,
    }
    if guard_frames is not None:
        report["guard_frames"] = guard_frames
        report["constraints"].append("same-source frame difference <= guard_frames")
    if screening is not None:
        report["screening"] = screening
        report["constraints"].append("descriptor RMS distance <= threshold_A")
    return partitions, report


def _mapping(index, partitions, stream=None):
    digest = hashlib.sha256()
    for side, sets in partitions.items():
        for (system, folder), rows in sets.items():
            for offset, row in enumerate(rows):
                entry = dict(row, dataset_id=index.dataset_id, split=side,
                             output_system=system, output_set=folder, output_frame=offset)
                line = (json.dumps(entry, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
                if stream is not None:
                    stream.write(line)
                digest.update(line)
    return digest.hexdigest()


def _copy_set(source, output, rows):
    import numpy as np

    # Sets without selected frames never reach this function. Keep the source
    # layout, including singleton frame axes and the exact numeric dtypes.
    output.mkdir(parents=True)
    for name in ("type.raw", "type_map.raw"):
        if not (output.parent / name).exists():
            shutil.copyfile(source.parent / name, output.parent / name)
    indices = np.asarray([row["frame"] for row in rows], dtype=np.intp)
    for name in REQUIRED_ARRAYS + OPTIONAL_ARRAYS:
        path = source / (name + ".npy")
        if name in OPTIONAL_ARRAYS and not path.is_file():
            continue
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        shape = (len(rows), *array.shape[1:])
        dest = np.lib.format.open_memmap(output / path.name, mode="w+", dtype=array.dtype, shape=shape)
        step = max(1, (8 << 20) // array[0].nbytes)
        for i in range(0, len(rows), step):
            dest[i:i + step] = array[indices[i:i + step]]
        dest.flush()
        del dest


def _write_side(stage, side, index, sets):
    root = stage / side
    for (system, folder), rows in sets.items():
        _copy_set(index.root / system / folder, root / system / folder, rows)
    write_sources(root / "sources.tsv", (
        dict(row, frame=i) for rows in sets.values() for i, row in enumerate(rows)
    ))
    file = stage / f"{side}-index.json"
    output = build_index(root, file, metadata=index.metadata)
    return _check_side(side, output, sets)


def _check_side(side, output, sets):
    """Match each reloaded child record to its exact assigned source frame."""
    if len(output.rows) != sum(map(len, sets.values())):
        raise ValueError(f"{side} readback frame count mismatch")
    fields = ("geometry_sha256", "labels_sha256", "source_id", "source_frame", "group")
    for row in output.rows:
        members = sets.get((row["system"], row["set"]))
        if not members or row["frame"] >= len(members):
            raise ValueError(f"{side} readback contains an unexpected frame: {row['frame_id']}")
        expected = members[row["frame"]]
        if (row.get("parent_frame_id") != expected["frame_id"]
                or _canonical(row["metadata"]) != _canonical(expected["metadata"])
                or any(row.get(k) != expected.get(k) for k in fields)):
            raise ValueError(f"{side} readback mismatch for frame {expected['frame_id']}")
    return {"index": output.path.name, "index_sha256": output.sha256, "dataset_id": output.dataset_id,
            "frames": len(output.rows), "sets": len(sets), "systems": len({key[0] for key in sets})}


def _fresh(path):
    if path.is_symlink() or path.exists():
        raise FileExistsError(f"Choose a new output directory: {path}")


def partition(index_path, output, *, strategy="system", test_ratio=0.2, seed=0, block_size=None, dry_run=False,
              expect_mapping=None, guard_frames=None, similarity_threshold=None,
              descriptor="local", neighbors=None, bins=None):
    """Validate the source and stage both subsets, their indexes, and a reversible frame map."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown partition strategy: {strategy!r}")
    if type(seed) is not int:
        raise ValueError("--seed must be an integer")
    if type(test_ratio) not in (int, float) or not 0 < test_ratio < 1:
        raise ValueError("--test-ratio must be strictly between 0 and 1")
    if strategy == "block":
        if type(block_size) is not int or block_size <= 0:
            raise ValueError("--strategy block requires a positive --block-size")
    elif block_size is not None:
        raise ValueError("--block-size only applies to --strategy block")
    path = Path(index_path).expanduser().resolve()
    target = Path(output).expanduser()
    _fresh(target)
    target = target.resolve()
    index = load_index(path)
    for protected in (path, index.root, index.sources):
        if protected is not None and (target.is_relative_to(protected) or protected.is_relative_to(target)):
            raise ValueError(f"Partition output must not overlap the source or index: {target}")
    screening = None
    if similarity_threshold is not None:
        from .similarity import options

        screening = dict(threshold_A=similarity_threshold, options=options(descriptor, neighbors, bins))
    elif descriptor != "local" or neighbors is not None or bins is not None:
        raise ValueError("Descriptor options require --similarity-threshold")
    partitions, report = _plan(index, strategy, block_size, seed, test_ratio,
                               guard_frames=guard_frames, screening=screening)
    report.update(dry_run=dry_run, verified=False)
    if dry_run or expect_mapping is not None:
        report["mapping_sha256"] = _mapping(index, partitions)
        if expect_mapping is not None and expect_mapping != report["mapping_sha256"]:
            raise ValueError("Partition plan differs from --expect-mapping")
    if dry_run:
        return report

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".nnpgen-partition-") as temp:
        stage = Path(temp) / "partition"
        stage.mkdir()
        report["splits"] = {side: _write_side(stage, side, index, sets)
                            for side, sets in partitions.items()}
        with (stage / "mapping.jsonl").open("xb") as stream:
            report["mapping_sha256"] = _mapping(index, partitions, stream)
        if load_index(path).sha256 != index.sha256:
            raise ValueError("Source index changed during partition")
        report["verified"] = True
        (stage / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                            encoding="utf-8")
        _fresh(target)
        stage.rename(target)
    return report


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--index", type=Path, required=True, help="Verified frame index JSON.")
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory outside the source dataset.")
    parser.add_argument("--strategy", choices=STRATEGIES, default="system",
                        help="Keep whole systems (default), groups, sources or source blocks, or randomize individual "
                             "frames. Exact geometries and declared source frames always stay together.")
    parser.add_argument("--test-ratio", type=float, default=0.2,
                        help="Nearest feasible nonempty test fraction (default: 0.2).")
    parser.add_argument("--seed", type=int, default=0, help="Seed for deterministic tie breaking (default: 0).")
    parser.add_argument("--block-size", type=int, help="Required for block. Group by source_id and source_frame // size.")
    from .similarity import add_descriptor_arguments

    parser.add_argument("--guard-frames", type=int,
                        help="Keep frames from the same source within this original index gap together.")
    parser.add_argument("--similarity-threshold", type=float,
                        help="Link all same-composition descriptor pairs within this RMS distance (A). Requires analysis.")
    add_descriptor_arguments(parser)
    parser.add_argument("--expect-mapping", help="Refuse any assignment different from this dry-run mapping SHA-256.")
    parser.add_argument("--dry-run", action="store_true", help="Verify inputs and report assignments without writing.")


def run(args):
    report = partition(args.index, args.output, strategy=args.strategy, test_ratio=args.test_ratio,
                       seed=args.seed, block_size=args.block_size, dry_run=args.dry_run,
                       expect_mapping=args.expect_mapping, guard_frames=args.guard_frames,
                       similarity_threshold=args.similarity_threshold, descriptor=args.descriptor,
                       neighbors=args.neighbors, bins=args.bins)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return report
