"""Portable, content-verified frame provenance for fixed-type periodic DP NPY data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from ..utils import write_new_json
from .manifest import _read_type_metadata, discover_groups, inspect_group

SCHEMA = "nnpgen.provenance.v1"
FIELDS = ("system", "set", "frame", "source_id", "source_frame", "group", "metadata", "parent_frame_id")
SHA = re.compile("[0-9a-f]{64}")


@dataclass(frozen=True)
class Index:
    path: Path
    root: Path
    sha256: str
    dataset_id: str
    metadata: dict
    rows: list[dict]
    sources: Path | None
    _state: dict

    def check_unchanged(self):
        """Detect writes between initial verification and a subsequent read."""
        if (_inventory(self.root, discover_groups([self.root]), self.sources) != self._state
                or _file_hash(self.path) != self.sha256):
            raise ValueError("index or inputs changed during verification")


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _object(text, name):
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError(f"duplicate JSON keys in {name}")
        return result

    value = json.loads(text, object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    _canonical(value)  # Also reject NaN and Infinity in nested annotations.
    return value


def _nullable_number(text: str) -> int | None:
    if not text:
        return None
    if not text.isascii() or not text.isdigit():
        raise ValueError(f"expected a zero-based nonnegative integer, got {text!r}")
    return int(text)


def _read_sources(content: bytes) -> dict:
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), delimiter="\t", strict=True)
    try:
        header = reader.fieldnames or []
    except csv.Error as exc:
        raise ValueError(f"invalid sources.tsv header: {exc}") from exc
    if (len(header) != len(set(header)) or not set(FIELDS[:3]) <= set(header)
            or set(header).difference(FIELDS)):
        raise ValueError(f"invalid sources.tsv columns, expected fields from {FIELDS}")
    results = {}
    try:
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"wrong source column count at line {reader.line_num}")
            key = row["system"], row["set"], _nullable_number(row["frame"])
            if key in results:
                raise ValueError(f"duplicate source row: {key}")
            source_id = row.get("source_id", "").strip() or None
            source_frame = _nullable_number(row.get("source_frame", ""))
            if (source_frame is None) != (source_id is None):
                raise ValueError(f"source_id and source_frame must be supplied together: {key}")
            parent = row.get("parent_frame_id") or None
            if parent is not None and not SHA.fullmatch(parent):
                raise ValueError(f"invalid parent_frame_id: {key}")
            results[key] = dict(source_id=source_id, source_frame=source_frame,
                                group=row.get("group", "").strip() or None,
                                metadata=_object(row.get("metadata") or "{}", f"metadata for {key}"),
                                parent_frame_id=parent)
    except csv.Error as exc:
        raise ValueError(f"invalid sources.tsv at line {reader.line_num}: {exc}") from exc
    return results


def write_sources(path: Path, rows, *, as_child=True) -> None:
    """Write a split sidecar in a new staging directory, linking each source frame."""
    with Path(path).open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            fields = {name: row.get(name) for name in FIELDS}
            fields["metadata"] = _canonical(row.get("metadata", {})).decode("utf-8")
            if as_child:
                fields["parent_frame_id"] = row["frame_id"]
            writer.writerow(fields)


def _numbers(array):
    """Canonicalize the supported numerical range without silently rounding integers."""
    import numpy as np

    data = np.asarray(array)
    if data.dtype.kind == "f" and data.dtype.itemsize > 8:
        raise ValueError("floating values wider than 64 bits cannot be fingerprinted")
    if data.dtype.kind in "iu" and (int(data.min()) < -(2**53) or int(data.max()) > 2**53):
        raise ValueError("integer values outside the exact float64 range cannot be fingerprinted")
    normalized = np.array(data, dtype="<f8", copy=True, order="C")
    normalized[normalized == 0] = 0.0  # Collapse signed zero.
    return normalized


def _fingerprints(arrays, codes, composition):
    import numpy as np

    coords = _numbers(arrays["coord"])
    forces = _numbers(arrays["force"])
    # Sort by species then x/y/z. Ties at coincident sites use the force
    # components only to make the label ordering deterministic.
    order = np.lexsort((*forces.T[::-1], *coords.T[::-1], codes))
    geometry = hashlib.sha256(_canonical(["geometry-v1", composition]))
    geometry.update(_numbers(arrays["box"]).tobytes())
    geometry.update(coords[order].tobytes())
    labels = hashlib.sha256(b"labels-v1")
    labels.update(_numbers(arrays["energy"]).tobytes())
    labels.update(forces[order].tobytes())
    if "virial" in arrays:
        labels.update(_numbers(arrays["virial"]).tobytes())
    return geometry.hexdigest(), labels.hexdigest()


def _open_arrays(folder: Path):
    import numpy as np

    return {p.stem: np.load(p, mmap_mode="r", allow_pickle=False)
            for p in sorted(folder.glob("*.npy"))}


def _frame(arrays, i):
    values = {"coord": arrays["coord"][i].reshape(-1, 3), "box": arrays["box"][i].reshape(3, 3),
              "energy": arrays["energy"][i].item(), "force": arrays["force"][i].reshape(-1, 3)}
    if "virial" in arrays:
        values["virial"] = arrays["virial"][i].reshape(3, 3)
    return values


def iter_frames(index: Index) -> Iterator[tuple[dict, dict]]:
    """Yield one frame at a time in the verified order. Keep input trees immutable."""
    current = None
    for row in index.rows:
        folder = index.root / row["system"] / row["set"]
        if folder != current:
            arrays = _open_arrays(folder)
            current = folder
        yield row, _frame(arrays, row["frame"])


def _source_records(root, sources):
    """Combine complete converter tables by rebasing each system to the common root."""
    if sources is not None:
        content = sources.read_bytes()
        return _read_sources(content), {"table": hashlib.sha256(content).hexdigest()}
    combined, digests = {}, {}
    for path in sorted(root.rglob("sources.tsv")):
        if not path.resolve(strict=True).is_relative_to(root):
            raise ValueError(f"source table outside dataset root: {path}")
        content = path.read_bytes()
        digests[path.relative_to(root).as_posix()] = hashlib.sha256(content).hexdigest()
        prefix = path.parent.relative_to(root)
        for (system, name, frame), record in _read_sources(content).items():
            key = (prefix / system).as_posix(), name, frame
            if key in combined:
                raise ValueError(f"overlapping source tables at {key}")
            combined[key] = record
    return combined, digests


def _inventory(root, groups, sources):
    """Detect external dependencies and concurrent writes to the indexed inputs."""
    def signature(path):
        st = path.stat()
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    tables = [sources] if sources is not None else root.rglob("sources.tsv")
    state = {path: signature(path) for path in tables}
    for group in groups:
        paths = [group / "type.raw", group / "type_map.raw"]
        for folder in group.glob("set.*"):
            if folder.is_dir():
                paths.extend(folder.glob("*.npy"))
                paths.append(folder)
        if (group / "nopbc").exists():
            raise ValueError(f"provenance currently requires periodic data: {group}")
        for path in paths:
            if not path.resolve(strict=True).is_relative_to(root):
                raise ValueError(f"input outside dataset root: {path}")
            state[path] = signature(path)
    return state


def _dataset_digest(data):
    # Keep the serialized working buffer bounded for long trajectories.
    h = hashlib.sha256(_canonical({k: v for k, v in data.items() if k != "rows"}))
    for row in data["rows"]:
        h.update(_canonical(row))
    return h.hexdigest()


def _snapshot(root: Path, sources: Path | None, metadata: dict) -> tuple[dict, dict]:
    import numpy as np

    files, rows = {}, []
    groups = discover_groups([root])
    if any(not group.is_relative_to(root) for group in groups):
        raise ValueError("a system resolves outside the dataset root")
    initial = _inventory(root, groups, sources)
    annotations, tables = _source_records(root, sources)
    for group in groups:
        system = group.relative_to(root).as_posix()
        info = inspect_group(group)
        for field in ("type", "type_map"):
            files[(group / (field + ".raw")).relative_to(root).as_posix()] = info[field + "_sha256"]
        types = _read_type_metadata(group)
        names = [types["type_map"][int(t)] for t in types["types"]]
        pairs = sorted(Counter(names).items())
        composition = "".join(f"{name}{count}" for name, count in pairs)
        codebook = {name: n for n, (name, count) in enumerate(pairs)}
        codes = np.array([codebook[name] for name in names])
        for item in info["sets"]:
            folder = group / item["name"]
            if item["extra_arrays"]:
                raise ValueError(f"unsupported NPY fields in {folder}: {item['extra_arrays']}")
            arrays = _open_arrays(folder)
            for field in arrays:
                file = folder / (field + ".npy")
                files[file.relative_to(root).as_posix()] = _file_hash(file)
            for i in range(item["frames"]):
                key = system, folder.name, i
                if tables and key not in annotations:
                    raise ValueError(f"missing source row: {key}")
                annotation = annotations.pop(key, None) or dict(
                    source_id=None, source_frame=None, group=None, metadata={}, parent_frame_id=None)
                geometry, labels = _fingerprints(_frame(arrays, i), codes, pairs)
                row = dict(system=system, set=folder.name, frame=i, natoms=len(names),
                           composition=composition, composition_key=[list(pair) for pair in pairs],
                           geometry_sha256=geometry, labels_sha256=labels, **annotation)
                row["frame_id"] = _digest(["frame-v1", row])
                rows.append(row)
    if annotations:
        raise ValueError(f"unknown source row: {next(iter(annotations))}")
    if _inventory(root, discover_groups([root]), sources) != initial:
        raise ValueError("input files changed while indexing")
    return dict(schema=SCHEMA, metadata=metadata, files=files, frames=len(rows), systems=len(groups),
                source_tables=tables, rows=rows), initial


def _index(path, root, sources, sha256, data, state):
    return Index(path, root, sha256, data["dataset_id"], data["metadata"], data["rows"], sources, state)


def _source_table(root, supplied):
    default = root / "sources.tsv"
    if supplied is not None:
        return Path(supplied).expanduser().resolve(strict=True)
    if default.exists() or default.is_symlink():
        if not default.resolve(strict=True).is_relative_to(root):
            raise ValueError(f"source table outside dataset root: {default}")
        return default
    return None


def build_index(root, output, *, sources=None, metadata=None) -> Index:
    """Write a relocatable snapshot and refuse to replace an existing path."""
    root = Path(root).expanduser().resolve(strict=True)
    output = Path(output).expanduser()
    if output.is_symlink() or output.exists():
        raise FileExistsError(f"choose a new index path: {output}")
    output = output.resolve()
    if output.is_relative_to(root):
        raise ValueError("write the index outside the dataset root")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a JSON object")
    table = _source_table(root, sources)
    data, state = _snapshot(root, table, metadata)
    data["dataset_id"] = _dataset_digest(data)
    data["root"] = os.path.relpath(root, output.parent)
    data["sources"] = os.path.relpath(table, output.parent) if table is not None else None
    write_new_json(output, data)
    return _index(output, root, table, _file_hash(output), data, state)


def load_index(path) -> Index:
    """Rebuild all fingerprints and compare every input and annotation."""
    path = Path(path).expanduser().resolve(strict=True)
    content = path.read_bytes()
    data = _object(content, "index")
    if data.get("schema") != SCHEMA:
        raise ValueError(f"unsupported index schema, expected {SCHEMA}")
    for key in ("root", "sources"):
        value = data.get(key)
        if key == "sources" and value is None and key in data:
            continue
        if not isinstance(value, str) or not value or Path(value).is_absolute():
            raise ValueError(f"index requires a relative {key} path")
    root = (path.parent / data.pop("root")).resolve(strict=True)
    source = data.pop("sources")
    table = _source_table(root, path.parent / source if source else None)
    if not isinstance(data.get("metadata"), dict):
        raise ValueError("invalid index metadata")
    dataset_id = data.pop("dataset_id", None)
    if not isinstance(data.get("rows"), list) or not isinstance(data.get("files"), dict):
        raise ValueError("invalid index rows or files")
    if _dataset_digest(data) != dataset_id:
        raise ValueError("index content does not match its dataset_id")
    del data["rows"]
    live, state = _snapshot(root, table, data["metadata"])
    if _dataset_digest(live) != dataset_id:
        changed = sorted(name for name in set(live["files"]) | set(data["files"])
                         if live["files"].get(name) != data["files"].get(name))
        reason = changed[:5] or ["source table or annotations"]
        raise ValueError(f"dataset changed since indexing: {reason}")
    live["dataset_id"] = dataset_id
    return _index(path, root, table, hashlib.sha256(content).hexdigest(), live, state)


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--root", type=Path, required=True, help="Periodic fixed-type Deep Potential NPY root.")
    parser.add_argument("--output", type=Path, required=True, help="New JSON index outside the dataset root.")
    parser.add_argument("--sources", type=Path, help="Complete frame TSV. Defaults to sources.tsv in the root if present.")
    parser.add_argument("--metadata", type=Path, help="JSON object to embed, e.g. units and labeling method.")


def _report(index):
    return dict(dataset_id=index.dataset_id, index_sha256=index.sha256, frames=len(index.rows),
                systems=len({r["system"] for r in index.rows}),
                source_frames=sum(r["source_id"] is not None for r in index.rows),
                grouped_frames=sum(r["group"] is not None for r in index.rows))


def run(args):
    metadata = _object(args.metadata.read_bytes(), "metadata") if args.metadata else None
    index = build_index(args.root, args.output, sources=args.sources, metadata=metadata)
    report = _report(index)
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def add_verify_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--index", type=Path, required=True, help="Recompute all NPY, type and source-table checksums.")
    parser.add_argument("--source-root", type=Path, help="Also verify original VASP or ABACUS inputs under this directory.")
    parser.add_argument("--frame-id", help="Include one verified frame record by full ID.")
    parser.add_argument("--export-sources", type=Path, help="Write a new editable TSV with one row per frame.")
    parser.add_argument("--expect-id", help="Require this externally recorded dataset ID.")


def _verify_upstream(index, root):
    root = root.expanduser().resolve(strict=True)
    checked = {}
    for row in index.rows:
        meta = row["metadata"]
        if "outcar" in meta and "poscar" in meta:
            keys = ["outcar", "poscar"]
        elif "log" in meta:
            keys = ["log"] + (["atom_order"] if "atom_order" in meta else [])
        else:
            raise ValueError(f"no original file references for {row['frame_id']}")
        for key in keys:
            entry = meta[key]
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                raise ValueError(f"invalid {key} file reference")
            relative = Path(entry["path"])
            path = (root / relative).resolve(strict=True)
            if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"invalid source path: {relative}")
            if path not in checked:
                checked[path] = _file_hash(path)
            if checked[path] != entry.get("sha256"):
                raise ValueError(f"upstream checksum mismatch: {relative}")
    return len(checked)


def run_verify(args):
    index = load_index(args.index)
    if args.expect_id is not None and index.dataset_id != args.expect_id:
        raise ValueError("dataset ID differs from --expect-id")
    report = dict(_report(index), valid=True, upstream_files_checked=None)
    if args.source_root:
        report["upstream_files_checked"] = _verify_upstream(index, args.source_root)
    if args.frame_id is not None:
        row = next((r for r in index.rows if r["frame_id"] == args.frame_id), None)
        if row is None:
            raise ValueError(f"unknown frame ID: {args.frame_id}")
        report["frame"] = row
    index.check_unchanged()
    if args.export_sources:
        target = args.export_sources.expanduser()
        if target.resolve().is_relative_to(index.root) or target.exists() or target.is_symlink():
            raise ValueError("choose a new sources TSV outside the dataset root")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
            staged = Path(staging) / "sources.tsv"
            write_sources(staged, index.rows, as_child=False)
            os.link(staged, target)
        report["sources_exported"] = len(index.rows)
    print(json.dumps(report, indent=2, sort_keys=True))
    return report
