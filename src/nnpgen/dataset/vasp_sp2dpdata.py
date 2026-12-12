#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Sequence, Tuple

if TYPE_CHECKING:
    import numpy as np


def _check_names(names: List[str]) -> None:
    if (not names or len(set(names)) != len(names)
            or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.+-]*", name) for name in names)):
        raise ValueError(f"Expected unique, nonempty type names: {names}")


def _extract_idx(name: str, prefix: str) -> int:
    m = re.match(r"^{0}(\d+)".format(re.escape(prefix)), name)
    if m:
        return int(m.group(1))
    return 10**12


def _frame_sort_key(frame_dir: Path) -> Tuple[int, int, str]:
    sys_name = frame_dir.parent.name
    frame_name = frame_dir.name
    return (_extract_idx(sys_name, "system_"), _extract_idx(frame_name, "frame_"), str(frame_dir))


def _read_input(path: Path, source_root: Path) -> Tuple[bytes, Dict[str, str]]:
    """Bind the parser and digest to the same bytes, resolving temporary links."""
    actual = path.resolve()
    try:
        relative = actual.relative_to(source_root)
    except ValueError as exc:
        raise ValueError("Source is outside --source-root, choose a common source directory") from exc
    payload = actual.read_bytes()
    return payload, {"path": relative.as_posix(), "sha256": hashlib.sha256(payload).hexdigest()}


def _parse_poscar(payload: bytes) -> Tuple[List[str], List[int]]:
    lines = payload.decode("utf-8").splitlines()
    if len(lines) < 7:
        raise ValueError("Invalid POSCAR (too short)")
    elements = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    _check_names(elements)
    if len(elements) != len(counts) or any(n <= 0 for n in counts):
        raise ValueError("POSCAR element/count mismatch")
    return elements, counts


def _find_last_index(lines: Sequence[str], token: str) -> int:
    for i in range(len(lines) - 1, -1, -1):
        if token in lines[i]:
            return i
    return -1


_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?")


def _float_tokens(line: str) -> List[float]:
    # VASP fixed-width fields may abut a minus sign. Never shift columns
    # silently when a value is replaced by asterisks or NaN.
    if _NUMBER.sub("", line).strip():
        return []
    return [float(tok.lower().replace("d", "e")) for tok in _NUMBER.findall(line)]


def _parse_energy(lines: Sequence[str]) -> float:
    for line in reversed(lines):
        if "TOTEN" in line and "energy" in line:
            m = re.search(r"TOTEN\s*=\s*(\S+)", line)
            if m and _NUMBER.fullmatch(m.group(1)):
                return float(m.group(1).lower().replace("d", "e"))
            raise ValueError("Invalid final TOTEN")
    raise ValueError("Cannot find TOTEN line")


def _parse_cell(lines: Sequence[str]) -> List[float]:
    idx = _find_last_index(lines, "VOLUME and BASIS-vectors are now")
    if idx < 0:
        raise ValueError("Cannot find cell block")

    cell: List[float] = []
    for i in range(3):
        row_idx = idx + 5 + i
        if row_idx >= len(lines):
            raise ValueError("Cell block truncated")
        vals = _float_tokens(lines[row_idx])
        if len(vals) < 3:
            raise ValueError("Invalid cell row: {0}".format(lines[row_idx]))
        cell.extend(vals[:3])
    return cell


def _parse_coord_force(lines: Sequence[str], natoms: int) -> Tuple[List[float], List[float]]:
    idx = _find_last_index(lines, "TOTAL-FORCE (eV/Angst)")
    if idx < 0:
        raise ValueError("Cannot find TOTAL-FORCE block")

    coords: List[float] = []
    forces: List[float] = []
    i = idx + 2
    while i < len(lines) and len(coords) < natoms * 3:
        vals = _float_tokens(lines[i])
        if len(vals) != 6:
            break
        coords.extend(vals[0:3])
        forces.extend(vals[3:6])
        i += 1

    if i < len(lines) and len(_float_tokens(lines[i])) == 6:
        raise ValueError(f"Extra atoms in TOTAL-FORCE block, expected {natoms}")
    if len(coords) != natoms * 3 or len(forces) != natoms * 3:
        raise ValueError("Incomplete coord/force block: got {0} atoms expected {1}".format(len(coords) // 3, natoms))
    return coords, forces


def _parse_virial(lines: Sequence[str]) -> List[float]:
    # OUTCAR line format near stress block:
    # Total    XX   YY   ZZ   XY   YZ   ZX
    for line in reversed(lines):
        if not re.match(r"^\s*Total\s+", line):
            continue
        vals = _float_tokens(line.partition("Total")[2])
        if len(vals) != 6:
            continue
        xx, yy, zz, xy, yz, zx = vals[:6]
        return [xx, xy, zx, xy, yy, yz, zx, yz, zz]
    raise ValueError("Cannot parse virial from OUTCAR")


def _parse_outcar(payload: bytes, natoms: int) -> Tuple[float, List[float], List[float], List[float], List[float], int]:
    import numpy as np

    lines = payload.decode("utf-8", errors="ignore").splitlines()
    # Do not pair a truncated final force block with a previous step's
    # electronic energy or stress. A fixed cell can span several steps.
    blocks = [i for i, line in enumerate(lines) if "TOTAL-FORCE (eV/Angst)" in line]
    if not blocks:
        raise ValueError("Cannot find TOTAL-FORCE block")
    start = blocks[-2] + 1 if len(blocks) > 1 else 0
    final = blocks[-1]
    if _find_last_index(lines, "VOLUME and BASIS-vectors are now") > final:
        raise ValueError("Cell update after final force block without matching forces")
    coords, forces = _parse_coord_force(lines, natoms)
    energy = _parse_energy(lines[final + 1:])
    cell = _parse_cell(lines[:final])
    virial = _parse_virial(lines[start:final])
    if not all(np.isfinite(a).all() for a in (energy, virial, forces, coords, cell)):
        raise ValueError("Non-finite OUTCAR values")
    # Single-point files have one force block. Multi-step files use the last block.
    source_frame = len(blocks) - 1
    return energy, virial, forces, coords, cell, source_frame


def _collect_frame_dirs(
    input_root: Path,
    require_finished_task_info: bool,
    require_tag_finished: bool,
    max_frames: int,
    frame_glob: str = "system_*/frame_*",
) -> List[Path]:
    frames: List[Path] = []
    if max_frames < 0 or not frame_glob or Path(frame_glob).is_absolute() or ".." in Path(frame_glob).parts:
        raise ValueError("Use a nonnegative --max-frames and a relative --frame-glob under the input root")
    for frame_dir in ([input_root] if frame_glob == "." else input_root.glob(frame_glob)):
        if not frame_dir.is_dir():
            continue

        if require_tag_finished and not (frame_dir / "tag_finished").is_file():
            continue

        if require_finished_task_info:
            ti = frame_dir / "task_info.json"
            if not ti.is_file():
                continue
            try:
                info = json.loads(ti.read_text())
            except (ValueError, OSError):
                continue
            if not isinstance(info, dict) or str(info.get("status", "")).strip().lower() != "finished":
                continue

        frames.append(frame_dir)

    frames = sorted(frames, key=_frame_sort_key)
    if max_frames > 0:
        frames = frames[:max_frames]
    return frames


def _write_raw(path: Path, rows: np.ndarray) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(str(path), rows)


def _write_type_files(output_dir: Path, elements: List[str], counts: List[int], type_order: List[str]) -> None:
    unknown = [e for e in elements if e not in type_order]
    if unknown:
        raise ValueError("Elements not in type order: {0}".format(unknown))

    map_index: Dict[str, int] = {e: i for i, e in enumerate(type_order)}

    with (output_dir / "type_map.raw").open("w") as f:
        for e in type_order:
            f.write(e + "\n")

    with (output_dir / "type.raw").open("w") as f:
        for elem, cnt in zip(elements, counts):
            t = map_index[elem]
            for _ in range(cnt):
                f.write(str(t) + "\n")


def _group_dir_name(group_idx_1based: int, elements: List[str], counts: List[int]) -> str:
    natoms = int(sum(counts))
    elems = "_".join(e.lower() for e in elements)
    return "group_{0:03d}_n{1}_{2}".format(group_idx_1based, natoms, elems)


def _convert_one_group(
    output_dir: Path,
    selected: List[Tuple[Path, Dict[str, str]]],
    elements: List[str],
    counts: List[int],
    type_order: List[str],
    *,
    source_root: Path,
    system: str,
    sources: csv.DictWriter,
) -> Dict[str, object]:
    import numpy as np

    natoms = int(sum(counts))

    all_energy: List[float] = []
    all_virial: List[List[float]] = []
    all_force: List[List[float]] = []
    all_coord: List[List[float]] = []
    all_box: List[List[float]] = []

    for index, (frame_dir, poscar) in enumerate(selected):
        try:
            payload, outcar = _read_input(frame_dir / "OUTCAR", source_root)
            e, v, f, c, b, source_frame = _parse_outcar(payload, natoms)
            del payload
            all_energy.append(e)
            all_virial.append(v)
            all_force.append(f)
            all_coord.append(c)
            all_box.append(b)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{frame_dir}/OUTCAR: {exc}") from exc
        sources.writerow({
            "system": system,
            "set": "set.000",
            "frame": index,
            "source_id": "vasp:" + outcar["sha256"],
            "source_frame": source_frame,
            "group": "",
            "metadata": json.dumps({"outcar": outcar, "poscar": poscar}, sort_keys=True),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    set_dir = output_dir / "set.000"
    set_dir.mkdir(parents=True, exist_ok=True)

    energy_arr = np.array(all_energy, dtype=float).reshape(-1, 1)
    box_arr = np.array(all_box, dtype=float)
    coord_arr = np.array(all_coord, dtype=float)
    force_arr = np.array(all_force, dtype=float)
    virial_arr = np.array(all_virial, dtype=float)

    _write_raw(output_dir / "energy.raw", energy_arr)
    _write_raw(output_dir / "box.raw", box_arr)
    _write_raw(output_dir / "coord.raw", coord_arr)
    _write_raw(output_dir / "force.raw", force_arr)
    _write_raw(output_dir / "virial.raw", virial_arr)

    np.save(str(set_dir / "energy.npy"), energy_arr.reshape(-1))
    np.save(str(set_dir / "box.npy"), box_arr)
    np.save(str(set_dir / "coord.npy"), coord_arr)
    np.save(str(set_dir / "force.npy"), force_arr)
    np.save(str(set_dir / "virial.npy"), virial_arr)

    _write_type_files(output_dir, elements, counts, type_order)

    summary = {
        "output_dir": str(output_dir),
        "natoms": natoms,
        "elements": elements,
        "counts": counts,
        "frames_selected": len(selected),
        "frames_converted": len(all_energy),
        "frames_skipped": 0,
        "type_order": type_order,
        "skipped_examples": [],
    }
    return summary


def _write_summary(directory, summary):
    with (directory / "convert_summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def add_vasp_sp2dpdata_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input-root", required=True, help="Root containing frame directories with POSCAR and OUTCAR")
    parser.add_argument("--output-dir", required=True, help="New or empty output DP dataset directory")
    parser.add_argument("--source-root", type=Path,
                        help="Base for resolved source paths in sources.tsv, defaults to --input-root. "
                             "Use a durable common parent when selecting frames via temporary symlinks.")
    parser.add_argument("--frame-glob", default="system_*/frame_*",
                        help="Relative directory glob. Use . for the root itself (default: system_*/frame_*)")
    parser.add_argument(
        "--type-order",
        help="Comma-separated global type_map order. By default use first appearance in selected POSCARs.",
    )
    parser.add_argument("--require-finished-task-info", action="store_true", help="Require task_info.json status=finished")
    parser.add_argument("--require-tag-finished", action="store_true", help="Require tag_finished file")
    parser.add_argument("--max-frames", type=int, default=0, help="Limit number of frames (0 means all)")


def run_vasp_sp2dpdata(args: argparse.Namespace) -> Dict[str, object]:
    input_root = Path(args.input_root).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    source_root = Path(getattr(args, "source_root", None) or input_root).expanduser().resolve()
    if not input_root.is_dir():
        raise ValueError(f"input-root does not exist: {input_root}")
    if not source_root.is_dir():
        raise ValueError(f"Source directory does not exist: {source_root}")
    if output_dir.is_symlink() or (output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir()))):
        raise FileExistsError(f"Choose a new or empty output directory: {output_dir}")

    frames = _collect_frame_dirs(
        input_root, args.require_finished_task_info, args.require_tag_finished,
        args.max_frames, getattr(args, "frame_glob", "system_*/frame_*"),
    )
    if not frames:
        raise ValueError(f"No eligible frames found under: {input_root}")

    grouped = {}
    names = {}
    for frame in frames:
        try:
            payload, poscar = _read_input(frame / "POSCAR", source_root)
            elements, counts = _parse_poscar(payload)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{frame}/POSCAR: {exc}") from exc
        for element in elements:
            names.setdefault(element, None)
        grouped.setdefault((tuple(elements), tuple(counts)), []).append((frame, poscar))

    order = getattr(args, "type_order", None)
    type_order = list(names) if order is None else [name.strip() for name in order.split(",")]
    _check_names(type_order)
    unknown = sorted(set(names).difference(type_order))
    if unknown:
        raise ValueError(f"Elements missing from --type-order: {unknown}")

    items = sorted(grouped.items(), key=lambda item: (sum(item[0][1]), item[0][0]))
    summaries = []
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=".nnpgen-convert-") as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        with (stage / "sources.tsv").open("x", encoding="utf-8", newline="") as handle:
            columns = ("system", "set", "frame", "source_id", "source_frame", "group", "metadata")
            sources = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
            sources.writeheader()
            for idx, ((elements, counts), selected) in enumerate(items, start=1):
                relative = "." if len(items) == 1 else _group_dir_name(idx, list(elements), list(counts))
                group = _convert_one_group(
                    stage / relative, selected, list(elements), list(counts), type_order,
                    source_root=source_root, system=relative, sources=sources,
                )
                group["output_dir"] = str(output_dir / relative)
                if len(items) > 1:
                    _write_summary(stage / relative, group)
                summaries.append(group)

        summary = {
            "input_root": str(input_root),
            "source_root": str(source_root),
            "sources": "sources.tsv",
            "output_dir": str(output_dir),
            "groups": summaries,
            "group_count": len(summaries),
            "frames_selected": len(frames),
            "frames_converted": len(frames),
            "frames_skipped": 0,
            "frames_skipped_invalid_poscar": 0,
            "invalid_poscar_examples": [],
            "type_order": type_order,
        }
        _write_summary(stage, summary)
        stage.rename(output_dir)

    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert VASP OUTCAR/POSCAR frames to DP data")
    add_vasp_sp2dpdata_arguments(parser)
    args = parser.parse_args()
    run_vasp_sp2dpdata(args)


if __name__ == "__main__":
    main()
