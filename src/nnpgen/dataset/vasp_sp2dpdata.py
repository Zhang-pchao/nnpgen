#!/usr/bin/env python3
from __future__ import annotations

import argparse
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


def _parse_poscar(poscar_path: Path) -> Tuple[List[str], List[int]]:
    lines = poscar_path.read_text().splitlines()
    if len(lines) < 7:
        raise ValueError("Invalid POSCAR (too short): {0}".format(poscar_path))
    elements = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    _check_names(elements)
    if len(elements) != len(counts) or any(n <= 0 for n in counts):
        raise ValueError("POSCAR element/count mismatch: {0}".format(poscar_path))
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


def _parse_outcar(outcar_path: Path, natoms: int) -> Tuple[float, List[float], List[float], List[float], List[float]]:
    import numpy as np

    lines = outcar_path.read_text(errors="ignore").splitlines()
    energy = _parse_energy(lines)
    cell = _parse_cell(lines)
    coords, forces = _parse_coord_force(lines, natoms)
    virial = _parse_virial(lines)
    if not all(np.isfinite(a).all() for a in (energy, virial, forces, coords, cell)):
        raise ValueError("Non-finite OUTCAR values")
    return energy, virial, forces, coords, cell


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
    frame_dirs: List[Path],
    elements: List[str],
    counts: List[int],
    type_order: List[str],
) -> Dict[str, object]:
    import numpy as np

    natoms = int(sum(counts))

    all_energy: List[float] = []
    all_virial: List[List[float]] = []
    all_force: List[List[float]] = []
    all_coord: List[List[float]] = []
    all_box: List[List[float]] = []

    for frame_dir in frame_dirs:
        try:
            e, v, f, c, b = _parse_outcar(frame_dir / "OUTCAR", natoms)
            all_energy.append(e)
            all_virial.append(v)
            all_force.append(f)
            all_coord.append(c)
            all_box.append(b)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{frame_dir}/OUTCAR: {exc}") from exc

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
        "frames_selected": len(frame_dirs),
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
    if not input_root.is_dir():
        raise ValueError(f"input-root does not exist: {input_root}")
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
            elements, counts = _parse_poscar(frame / "POSCAR")
        except (OSError, ValueError) as exc:
            raise ValueError(f"{frame}/POSCAR: {exc}") from exc
        for element in elements:
            names.setdefault(element, None)
        grouped.setdefault((tuple(elements), tuple(counts)), []).append(frame)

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
        for idx, ((elements, counts), selected) in enumerate(items, start=1):
            relative = "." if len(items) == 1 else _group_dir_name(idx, list(elements), list(counts))
            group = _convert_one_group(stage / relative, selected, list(elements), list(counts), type_order)
            group["output_dir"] = str(output_dir / relative)
            if len(items) > 1:
                _write_summary(stage / relative, group)
            summaries.append(group)

        summary = {
            "input_root": str(input_root),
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
