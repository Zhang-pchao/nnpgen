"""DPA4C-compatible LMDB conversion, validation, and round-trip comparison."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import numpy as np

from ..utils import write_new_json
from .manifest import (
    _read_type_metadata,
    inspect_group,
    manifest_sha256,
    read_manifest,
)


SCHEMA = "nnpgen.dpa4c-lmdb.v1"
LEGACY_SCHEMA = "legacy-dpa4c"


def _dependencies() -> Tuple[Any, Any]:
    try:
        import lmdb  # type: ignore
        import msgpack  # type: ignore
    except ImportError as exc:
        raise RuntimeError("LMDB support requires `python -m pip install -e '.[lmdb]'`.") from exc
    return lmdb, msgpack


def _parse_type_map(value: str) -> List[str]:
    names = [item.strip() for item in str(value).split(",") if item.strip()]
    if not names:
        return []
    if len(names) != len(set(names)):
        raise ValueError("type-map names must be unique")
    return names


def _pack_array(value: np.ndarray) -> Dict[str, Any]:
    import numpy as np

    array = np.ascontiguousarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError("packed arrays must have a real numeric dtype")
    return {"type": array.dtype.str, "shape": list(array.shape), "data": array.tobytes()}


def _unpack_array(value: Mapping[str, Any]) -> np.ndarray:
    import numpy as np

    try:
        dtype = np.dtype(str(value["type"]))
        shape = value["shape"]
        data = value["data"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid packed array") from exc
    if dtype.kind not in "iuf" or not isinstance(data, bytes):
        raise ValueError("invalid packed array dtype or data")
    if not isinstance(shape, list) or not all(type(i) is int and i > 0 for i in shape):
        raise ValueError("invalid packed array shape")
    expected = math.prod(shape) * dtype.itemsize
    if len(data) != expected:
        raise ValueError("packed array byte count does not match shape and dtype")
    return np.frombuffer(data, dtype=dtype).reshape(shape)


def _frame_key(index: int) -> bytes:
    return f"{int(index):012d}".encode("ascii")


def _manifest_systems(manifest: Path) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    rows = read_manifest(manifest)
    infos: List[Dict[str, Any]] = []
    for row in rows:
        group = Path(row["system_path"])
        if (group / "nopbc").exists():
            raise ValueError(f"nonperiodic systems cannot be encoded in this LMDB schema: {group}")
        info = inspect_group(group)
        if row.get("frames") and int(row["frames"]) != int(info["frames"]):
            raise ValueError(f"manifest frame count mismatch: {group}")
        if row.get("natoms") and int(row["natoms"]) != int(info["natoms"]):
            raise ValueError(f"manifest atom count mismatch: {group}")
        for key in ("type_map_sha256", "type_sha256"):
            if row.get(key) and row[key] != info[key]:
                raise ValueError(f"manifest {key} mismatch: {group}")
        for item in info["sets"]:
            if item.get("extra_arrays"):
                raise ValueError(f"unsupported NPY arrays in {item['path']}: {item['extra_arrays']}")
        infos.append(info)
    return rows, infos


def _canonical_type_map(infos: Sequence[Mapping[str, Any]], requested: str) -> List[str]:
    explicit = _parse_type_map(requested)
    if explicit:
        return explicit
    result: List[str] = []
    for info in infos:
        for name in info["type_map"]:
            if name not in result:
                result.append(name)
    if not result:
        raise ValueError("could not infer a non-empty type map")
    return result


def _estimated_map_size(rows: Sequence[Mapping[str, str]]) -> int:
    total = 0
    for row in rows:
        group = Path(row["system_path"])
        for path in group.glob("set.*/*.npy"):
            if path.is_file():
                total += path.stat().st_size
    return max(64 * 1024 * 1024, total * 3 + 16 * 1024 * 1024)


def _new_path(path: Path) -> Path:
    path = Path(path).expanduser()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing existing output: {path}")
    return path.parent.resolve() / path.name


def _atomic_staging_path(output: Path) -> Path:
    return _new_path(output.with_name(f".{output.name}.staging.{os.getpid()}"))


def _source_types(info: Mapping[str, Any], global_index: Mapping[str, int]) -> np.ndarray:
    import numpy as np

    group = Path(info["system_path"])
    current = _read_type_metadata(group)
    if any(current[key] != info[key] for key in ("type_map_sha256", "type_sha256")):
        raise ValueError(f"type metadata changed during processing: {group}")
    missing = [name for name in current["type_map"] if name not in global_index]
    if missing:
        raise ValueError(f"dataset elements missing from global type map at {group}: {missing}")
    remap = np.asarray([global_index[name] for name in current["type_map"]], dtype=np.int32)
    return remap[current["types"]]


def _source_sets(info: Mapping[str, Any], cap: int) -> Iterable[Tuple[int, Dict[str, Any], int]]:
    """Visit the same first N frames per system in conversion and comparison."""
    import numpy as np

    remaining = cap or info["frames"]
    for set_id, item in enumerate(info["sets"]):
        if remaining <= 0:
            break
        names = ["coord", "box", "energy", "force"]
        if item["virial_frames"]:
            names.append("virial")
        arrays = {
            name: np.load(Path(item["path"]) / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            for name in names
        }
        if any(list(array.shape) != item["shapes"][name] for name, array in arrays.items()):
            raise ValueError(f"NPY array shape changed while reading {item['path']}")
        count = min(remaining, item["frames"])
        yield set_id, arrays, count
        remaining -= count


def _source_values(arrays: Mapping[str, Any], offset: int, natoms: int) -> Dict[str, np.ndarray]:
    import numpy as np

    values = {
        "coords": np.asarray(arrays["coord"][offset]).reshape(natoms, 3),
        "cells": np.asarray(arrays["box"][offset]).reshape(3, 3),
        "energies": np.asarray(arrays["energy"][offset]).reshape(1),
        "forces": np.asarray(arrays["force"][offset]).reshape(natoms, 3),
    }
    if "virial" in arrays:
        values["virials"] = np.asarray(arrays["virial"][offset]).reshape(9)
    return values


def convert_npy_to_lmdb(
    manifest: Path,
    output: Path,
    report_path: Path,
    type_map: str = "",
    max_frames_per_system: int = 0,
    map_size: int = 0,
) -> Dict[str, Any]:
    """Convert a manifest of DPData groups into the DPA4C LMDB schema."""

    import numpy as np

    if type(max_frames_per_system) is not int or max_frames_per_system < 0:
        raise ValueError("max-frames-per-system must be a non-negative integer")
    if type(map_size) is not int or map_size < 0:
        raise ValueError("map_size must be a non-negative integer")
    output = _new_path(output)
    report_path = _new_path(report_path)
    staging = _atomic_staging_path(output)
    if report_path.is_relative_to(output) or report_path.is_relative_to(staging):
        raise ValueError("report must be outside the LMDB directory")
    if output.is_relative_to(report_path):
        raise ValueError("report cannot be an ancestor of the LMDB directory")
    lmdb, msgpack = _dependencies()
    source_digest = manifest_sha256(Path(manifest))
    rows, infos = _manifest_systems(Path(manifest))
    global_type_map = _canonical_type_map(infos, type_map)
    global_index = {name: index for index, name in enumerate(global_type_map)}
    size = map_size or _estimated_map_size(rows)
    output.parent.mkdir(parents=True, exist_ok=True)

    frame_nlocs: List[int] = []
    frame_system_ids: List[int] = []
    frame_set_ids: List[int] = []
    system_info: List[Dict[str, Any]] = []
    block_frames: Counter[str] = Counter()
    label_frames: Counter[str] = Counter()
    frame_index = 0
    virial_frames = 0
    environment = None
    transaction = None
    staging.mkdir()
    try:
        environment = lmdb.open(str(staging), map_size=size, subdir=True, meminit=False)
        transaction = environment.begin(write=True)
        for system_id, (row, info) in enumerate(zip(rows, infos)):
            group = Path(row["system_path"])
            atom_types = _source_types(info, global_index)
            packed_atom_types = _pack_array(atom_types)
            source_frames = int(info["frames"])
            converted = 0
            for set_id, arrays, nframes in _source_sets(info, max_frames_per_system):
                if "virial" in arrays:
                    virial_frames += nframes
                for offset in range(nframes):
                    values = _source_values(arrays, offset, int(atom_types.size))
                    frame = {name: _pack_array(value) for name, value in values.items()}
                    frame["atom_types"] = packed_atom_types
                    transaction.put(_frame_key(frame_index), msgpack.packb(frame, use_bin_type=True))
                    frame_nlocs.append(int(atom_types.size))
                    frame_system_ids.append(system_id)
                    frame_set_ids.append(set_id)
                    frame_index += 1
                    converted += 1
                    block_frames[str(row.get("block", "unknown"))] += 1
                    label = str(row.get("label", ""))
                    if label:
                        label_frames[label] += 1
                    if frame_index % 1024 == 0:
                        transaction.commit()
                        transaction = environment.begin(write=True)
            if converted <= 0:
                raise ValueError(f"zero converted frames: {group}")
            global_type_counts = np.bincount(atom_types, minlength=len(global_type_map)).astype(int).tolist()
            system_info.append(
                {
                    "system_path": str(group),
                    "block": str(row.get("block", "unknown")),
                    "label": str(row.get("label", "")),
                    # DeepMD's LMDB reader uses the first system's ``natoms``
                    # list to initialize its type layout. Keep that field in
                    # the established per-type-count form and retain the
                    # total separately for human-readable provenance.
                    "natoms": global_type_counts,
                    "natoms_total": int(atom_types.size),
                    "type_map": list(info["type_map"]),
                    "type_counts": list(info["counts"]),
                    "frames_source": source_frames,
                    "frames_converted": converted,
                }
            )

        if transaction is not None:
            transaction.commit()
            transaction = None
        metadata = {
            "schema": SCHEMA,
            "nframes": frame_index,
            "frame_idx_fmt": "012d",
            "type_map": global_type_map,
            "system_info": system_info,
            "system_paths": [str(row["system_path"]) for row in rows],
            "system_blocks": [str(row.get("block", "unknown")) for row in rows],
            "system_labels": [str(row.get("label", "")) for row in rows],
            "frame_nlocs": frame_nlocs,
            "frame_system_ids": frame_system_ids,
            "frame_set_ids": frame_set_ids,
            "source_manifest": str(Path(manifest).expanduser().resolve()),
            "source_manifest_sha256": source_digest,
        }
        with environment.begin(write=True) as metadata_txn:
            metadata_txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        environment.sync()
        environment.close()
        environment = None
        if manifest_sha256(Path(manifest)) != source_digest:
            raise ValueError("manifest changed during conversion")
        validation = validate_lmdb(staging, full=True)
        if not validation["valid"]:
            raise ValueError("staged LMDB validation failed: " + "; ".join(validation["errors"][:5]))
        report = {
            "status": "PASS",
            "checked_frames": validation["checked_frames"],
            "schema": SCHEMA,
            "manifest": str(Path(manifest).expanduser().resolve()),
            "manifest_sha256": metadata["source_manifest_sha256"],
            "output": str(output),
            "systems": len(rows),
            "frames": frame_index,
            "blocks": dict(sorted(block_frames.items())),
            "labels": dict(sorted(label_frames.items())),
            "natoms_min": min(frame_nlocs),
            "natoms_max": max(frame_nlocs),
            "virial_frames": virial_frames,
            "type_map": global_type_map,
            "map_size": size,
            "max_frames_per_system": int(max_frames_per_system),
        }
        write_new_json(report_path, report)
        try:
            staging.rename(_new_path(output))
        except BaseException:
            report_path.unlink()
            raise
        return report
    except BaseException as exc:
        if environment is not None:
            environment.close()
        shutil.rmtree(staging, ignore_errors=True)
        if isinstance(exc, lmdb.MapFullError):
            raise ValueError(f"LMDB map size is too small ({size} bytes); pass a larger --map-size-gib") from exc
        if isinstance(exc, lmdb.Error):
            raise ValueError(f"LMDB write failed: {exc}") from exc
        raise


def _decode_frame(raw: bytes, msgpack: Any) -> Dict[str, np.ndarray]:
    import numpy as np

    decoded = msgpack.unpackb(raw, raw=False)
    if not isinstance(decoded, dict):
        raise ValueError("LMDB frame value is not a mapping")
    result: Dict[str, np.ndarray] = {}
    for name, value in decoded.items():
        result[str(name)] = _unpack_array(value)
    return result


def _check_type_map(names: Sequence[str]) -> None:
    if (
        not isinstance(names, (list, tuple))
        or not names
        or not all(isinstance(name, str) and name.strip() == name and name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("type_map must contain unique nonempty names")


def _read_metadata(transaction: Any, msgpack: Any) -> Dict[str, Any]:
    raw = transaction.get(b"__metadata__")
    if not raw:
        raise ValueError("missing __metadata__")
    metadata = msgpack.unpackb(raw, raw=False)
    if not isinstance(metadata, dict) or not metadata:
        raise ValueError("invalid __metadata__")
    schema = metadata.get("schema")
    if schema not in (None, "", SCHEMA):
        raise ValueError(f"unsupported schema: {schema}")
    if metadata.get("frame_idx_fmt", "012d") != "012d":
        raise ValueError("unsupported frame_idx_fmt")
    if schema == SCHEMA and metadata.get("label_policy") not in (None, "force-matching"):
        raise ValueError("unsupported label_policy")
    nframes = metadata.get("nframes")
    if type(nframes) is not int or nframes <= 0:
        raise ValueError("metadata nframes must be a positive integer")
    if transaction.stat()["entries"] != nframes + 1:
        raise ValueError("LMDB entry count does not match nframes plus metadata")
    _check_type_map(metadata.get("type_map"))
    paths = metadata.get("system_paths")
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p for p in paths):
        raise ValueError("metadata system_paths must be a nonempty list of paths")
    for field in ("frame_nlocs", "frame_system_ids", "frame_set_ids"):
        if field == "frame_set_ids" and field not in metadata:
            continue
        values = metadata.get(field)
        if not isinstance(values, list) or len(values) != nframes:
            raise ValueError(f"{field} length does not match nframes")
        minimum = 1 if field == "frame_nlocs" else 0
        if any(type(i) is not int or i < minimum for i in values):
            raise ValueError(f"invalid integer in {field}")
    per_system = Counter(metadata["frame_system_ids"])
    if len(per_system) != len(paths) or max(per_system) >= len(paths):
        raise ValueError("frame_system_ids do not match system_paths")

    if schema == SCHEMA:
        # The force-only writer has a single object, the NPY writer a list.
        systems = metadata.get("system_info")
        if isinstance(systems, dict):
            systems = [systems]
        if not isinstance(systems, list) or len(systems) != len(paths):
            raise ValueError("system_info does not match system_paths")
        for index, system in enumerate(systems):
            if not isinstance(system, dict):
                raise ValueError("invalid system_info entry")
            counts = system.get("natoms")
            if (
                not isinstance(counts, list) or len(counts) != len(metadata["type_map"])
                or any(type(n) is not int or n < 0 for n in counts) or not sum(counts)
            ):
                raise ValueError("invalid per-type atom counts in system_info")
            for field, expected in (("natoms_total", sum(counts)), ("frames_converted", per_system[index]),
                                    ("nframes", per_system[index])):
                if field in system and (type(system[field]) is not int or system[field] != expected):
                    raise ValueError(f"system_info {field} mismatch")
        totals = [sum(s["natoms"]) for s in systems]
        if any(n != totals[i] for n, i in zip(metadata["frame_nlocs"], metadata["frame_system_ids"])):
            raise ValueError("frame_nlocs do not match system_info")
        metadata["system_info"] = systems
    return metadata


def _read_frame(transaction: Any, msgpack: Any, metadata: Dict[str, Any], index: int) -> Dict[str, np.ndarray]:
    import numpy as np

    raw = transaction.get(_frame_key(index))
    if not raw:
        raise ValueError("missing frame key")
    frame = _decode_frame(raw, msgpack)
    natoms = metadata["frame_nlocs"][index]
    shapes = {
        "atom_types": (natoms,), "coords": (natoms, 3), "cells": (3, 3), "forces": (natoms, 3),
    }
    force_only = metadata.get("label_policy") == "force-matching"
    if force_only:
        shapes["atom_pref"] = (natoms, 1)
        if set(frame) != set(shapes):
            raise ValueError("missing or forbidden force-only labels")
    else:
        shapes["energies"] = (1,)
        if "virials" in frame:
            shapes["virials"] = (9,)
    for name, shape in shapes.items():
        if name not in frame or frame[name].shape != shape:
            raise ValueError(f"missing {name} or unexpected shape, expected {shape}")
    for name, values in frame.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains NaN/Inf")
    if force_only and np.any(frame["atom_pref"] <= 0):
        raise ValueError("nonpositive atom_pref")
    types = frame["atom_types"]
    ntypes = len(metadata["type_map"])
    if types.dtype.kind not in "iu" or np.any(types < 0) or np.any(types >= ntypes):
        raise ValueError("invalid atom_types indices")
    if metadata.get("schema") == SCHEMA:
        system = metadata["system_info"][metadata["frame_system_ids"][index]]
        if np.bincount(types.astype(np.intp, copy=False), minlength=ntypes).tolist() != system["natoms"]:
            raise ValueError("atom_types composition differs from system_info")
    return frame


def validate_lmdb(
    input_path: Path,
    full: bool = False,
    sample_frames: int = 3,
) -> Dict[str, Any]:
    """Validate metadata and representative/all DPA4C LMDB frame values."""

    import numpy as np

    if type(sample_frames) is not int or sample_frames < 0 or (not full and not sample_frames):
        raise ValueError("sample-frames must be positive when sampling")
    lmdb, msgpack = _dependencies()
    input_path = Path(input_path).expanduser().resolve()
    if not input_path.is_dir():
        raise ValueError(f"LMDB directory not found: {input_path}")
    errors: List[str] = []
    checked = 0
    metadata: Dict[str, Any] = {}
    decode_errors = (TypeError, ValueError, OverflowError, msgpack.UnpackException)
    try:
        with lmdb.open(str(input_path), readonly=True, lock=False) as env, env.begin() as txn:
            metadata = _read_metadata(txn, msgpack)
            nframes = metadata["nframes"]
            indices = range(nframes) if full else np.linspace(
                0, nframes - 1, min(sample_frames, nframes), dtype=int
            ).tolist()
            for index in indices:
                try:
                    _read_frame(txn, msgpack, metadata, index)
                    checked += 1
                except decode_errors as exc:
                    if len(errors) < 10:
                        errors.append(f"frame {index}: {exc}")
    except (lmdb.Error, *decode_errors) as exc:
        errors.append(f"invalid LMDB or metadata: {exc}")
    return {
        "status": "FAIL" if errors else "PASS",
        "valid": not errors,
        "schema": metadata.get("schema") or LEGACY_SCHEMA,
        "input": str(input_path),
        "systems": len(metadata.get("system_paths", [])),
        "frames": metadata.get("nframes", 0),
        "checked_frames": checked,
        "validation_mode": "full" if full else "sample",
        "type_map": metadata.get("type_map", []),
        "errors": errors,
    }


def compare_npy_lmdb(
    manifest: Path,
    lmdb_path: Path,
    output: Optional[Path] = None,
    atol: float = 0.0,
    max_errors: int = 10,
    max_frames_per_system: int = 0,
) -> Dict[str, Any]:
    """Compare source frames with the LMDB, applying only an explicit per-system cap."""

    import numpy as np

    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and non-negative")
    if type(max_errors) is not int or max_errors < 1:
        raise ValueError("max-errors must be positive")
    if type(max_frames_per_system) is not int or max_frames_per_system < 0:
        raise ValueError("max-frames-per-system must be a non-negative integer")
    if output is not None:
        output = _new_path(output)
    source_digest = manifest_sha256(Path(manifest))
    rows, infos = _manifest_systems(Path(manifest))
    lmdb, msgpack = _dependencies()
    lmdb_path = Path(lmdb_path).expanduser().resolve()
    errors: List[str] = []
    compared = 0
    max_diffs: Dict[str, float] = {}
    expected_frames = sum(min(info["frames"], max_frames_per_system or info["frames"]) for info in infos)

    def mismatch(message: str) -> None:
        if len(errors) < max_errors:
            errors.append(message)

    decode_errors = (TypeError, ValueError, OverflowError, msgpack.UnpackException)
    try:
        with lmdb.open(str(lmdb_path), readonly=True, lock=False) as env, env.begin() as txn:
            metadata = _read_metadata(txn, msgpack)
            if metadata.get("source_manifest_sha256") != source_digest:
                mismatch("source manifest SHA256 differs from LMDB metadata")
            if metadata["nframes"] != expected_frames:
                raise ValueError(f"LMDB frame count {metadata['nframes']} != expected frame count {expected_frames}")
            global_index = {name: index for index, name in enumerate(metadata["type_map"])}
            frame_index = 0
            for system_id, info in enumerate(infos):
                expected_types = _source_types(info, global_index)
                for set_id, arrays, nframes in _source_sets(info, max_frames_per_system):
                    for offset in range(nframes):
                        index = frame_index
                        frame_index += 1
                        if metadata["frame_system_ids"][index] != system_id:
                            mismatch(f"frame {index} system index differs from NPY source")
                        if "frame_set_ids" in metadata and metadata["frame_set_ids"][index] != set_id:
                            mismatch(f"frame {index} set index differs from NPY source")
                        try:
                            frame = _read_frame(txn, msgpack, metadata, index)
                        except decode_errors as exc:
                            mismatch(f"frame {index}: {exc}")
                            continue
                        expected = _source_values(arrays, offset, int(expected_types.size))
                        expected["atom_types"] = expected_types
                        if set(frame) != set(expected):
                            mismatch(f"frame {index} field names differ from NPY source")
                        for name, values in expected.items():
                            actual = frame.get(name)
                            if actual is None or actual.shape != values.shape:
                                mismatch(f"frame {index} {name} missing or wrong shape")
                                continue
                            with np.errstate(over="ignore", invalid="ignore"):
                                delta = float(np.max(np.abs(np.subtract(actual, values, dtype=np.longdouble))))
                            if not math.isfinite(delta):
                                mismatch(f"frame {index} {name} has nonfinite difference")
                                continue
                            max_diffs[name] = max(max_diffs.get(name, 0.0), delta)
                            if delta > (0.0 if name == "atom_types" else atol):
                                mismatch(f"frame {index} {name} differs from NPY source")
                        compared += 1
    except (lmdb.Error, *decode_errors) as exc:
        mismatch(str(exc) or "invalid LMDB or metadata")
    if manifest_sha256(Path(manifest)) != source_digest:
        mismatch("manifest changed during comparison")
    report = {
        "status": "FAIL" if errors else "PASS",
        "valid": not errors,
        "manifest": str(Path(manifest).expanduser().resolve()),
        "lmdb": str(lmdb_path),
        "systems": len(rows),
        "frames_expected": expected_frames,
        "frames_compared": compared,
        "max_frames_per_system": max_frames_per_system,
        "atol": float(atol),
        "max_abs_difference": dict(sorted(max_diffs.items())),
        "errors": errors,
    }
    if output is not None:
        write_new_json(output, report)
    return report


def write_force_lmdb(
    frames: Iterable[Mapping[str, np.ndarray]],
    output: Path,
    type_map: Sequence[str],
    nframes: int,
    natoms: int,
    *,
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write positive linear atom_pref weights and forces, without energy labels."""
    import numpy as np

    _check_type_map(type_map)
    if type(nframes) is not int or type(natoms) is not int or nframes <= 0 or natoms <= 0:
        raise ValueError("nframes and natoms must be positive integers")
    output = _new_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lmdb, msgpack = _dependencies()
    staging = _atomic_staging_path(output)
    env = None
    staging.mkdir()
    try:
        env = lmdb.open(
            str(staging), map_size=max(64 * 1024**2, nframes * (1024 + natoms * 128))
        )
        count = 0
        with env.begin(write=True) as txn:
            counts = None
            for frame in frames:
                required = {"atom_types", "coords", "cells", "forces", "atom_pref"}
                if set(frame) != required:
                    raise ValueError(
                        "force-only frames require exactly atom_types, coords, cells, forces, atom_pref"
                    )
                types = np.asarray(frame["atom_types"])
                if not np.issubdtype(types.dtype, np.integer):
                    raise ValueError("atom_types must be integer")
                if (
                    types.shape != (natoms,)
                    or np.any(types < 0)
                    or np.any(types >= len(type_map))
                ):
                    raise ValueError("atom_types shape or indices are invalid")
                frame_counts = np.bincount(types.astype(np.intp, copy=False), minlength=len(type_map)).tolist()
                if counts is None:
                    counts = frame_counts
                elif counts != frame_counts:
                    raise ValueError(
                        "force-matching writer requires a fixed composition"
                    )
                txn.put(
                    _frame_key(count),
                    msgpack.packb(
                        {
                            key: _pack_array(np.asarray(value))
                            for key, value in frame.items()
                        },
                        use_bin_type=True,
                    ),
                )
                count += 1
            if count != nframes:
                raise ValueError("frame count differs from declared nframes")
            metadata = {
                "schema": SCHEMA,
                "label_policy": "force-matching",
                "nframes": count,
                "frame_idx_fmt": "012d",
                "type_map": list(type_map),
                "frame_nlocs": [natoms] * count,
                "frame_system_ids": [0] * count,
                "system_paths": ["mapped-force-records"],
                "system_info": {"natoms": counts, "nframes": count},
            }
            txn.put(b"__metadata__", msgpack.packb(metadata, use_bin_type=True))
        env.sync()
        env.close()
        env = None
        report = validate_lmdb(staging, full=True)
        if not report["valid"]:
            raise ValueError("; ".join(report["errors"][:5]))
        if provenance is not None:
            write_new_json(staging / "nnpgen-provenance.json", provenance)
        staging.rename(_new_path(output))
        report["input"] = str(output)
        return report
    except BaseException as exc:
        if env is not None:
            env.close()
        shutil.rmtree(staging, ignore_errors=True)
        if isinstance(exc, lmdb.Error):
            raise ValueError(f"force-only LMDB write failed: {exc}") from exc
        raise


def add_convert_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, required=True, help="TSV manifest produced by dataset build-manifest.")
    parser.add_argument("--output", type=Path, required=True, help="New LMDB directory; existing targets are refused.")
    parser.add_argument("--report", type=Path, required=True, help="JSON conversion report.")
    parser.add_argument("--type-map", default="", help="Comma-separated canonical type map; omitted means first-seen union.")
    parser.add_argument("--max-frames-per-system", type=int, default=0, help="Keep only the first N frames per system; 0 means all.")
    parser.add_argument("--map-size-gib", type=float, default=0.0, help="LMDB map size in GiB; 0 means estimate from source NPY files.")


def run_convert(args: argparse.Namespace) -> Dict[str, Any]:
    if not math.isfinite(args.map_size_gib) or args.map_size_gib < 0:
        raise ValueError("map-size-gib must be finite and non-negative")
    size = int(float(args.map_size_gib) * 1024**3) if float(args.map_size_gib) else 0
    report = convert_npy_to_lmdb(args.manifest, args.output, args.report, args.type_map, args.max_frames_per_system, size)
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def add_validate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", dest="input_path", type=Path, required=True, help="LMDB directory to validate.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON validation report.")
    parser.add_argument("--full", action="store_true", help="Decode every frame instead of representative frames.")
    parser.add_argument("--sample-frames", type=int, default=3, help="Representative frames to check when --full is absent.")


def run_validate(args: argparse.Namespace) -> Dict[str, Any]:
    report = validate_lmdb(args.input_path, args.full, args.sample_frames)
    if args.output:
        write_new_json(_new_path(args.output), report)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["valid"]:
        raise ValueError("LMDB validation failed: " + "; ".join(report["errors"]))
    return report


def add_compare_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, required=True, help="Source TSV manifest.")
    parser.add_argument("--lmdb", dest="lmdb_path", type=Path, required=True, help="LMDB directory to compare.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON comparison report.")
    parser.add_argument("--atol", type=float, default=0.0, help="Absolute tolerance for floating-point fields.")
    parser.add_argument("--max-frames-per-system", type=int, default=0,
                        help="Match the conversion cap explicitly; 0 compares all source frames.")
    parser.add_argument("--max-errors", type=int, default=10, help="Maximum mismatch messages to retain.")


def run_compare(args: argparse.Namespace) -> Dict[str, Any]:
    report = compare_npy_lmdb(
        args.manifest, args.lmdb_path, args.output, args.atol, args.max_errors, args.max_frames_per_system
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["valid"]:
        raise ValueError("NPY/LMDB comparison failed: " + "; ".join(report["errors"]))
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Convert and validate DPA4C-compatible LMDB datasets.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    convert_parser = subparsers.add_parser("convert")
    add_convert_arguments(convert_parser)
    validate_parser = subparsers.add_parser("validate")
    add_validate_arguments(validate_parser)
    compare_parser = subparsers.add_parser("compare")
    add_compare_arguments(compare_parser)
    args = parser.parse_args(argv)
    if args.command == "convert":
        run_convert(args)
    elif args.command == "validate":
        run_validate(args)
    else:
        run_compare(args)


if __name__ == "__main__":
    main()
