#!/usr/bin/env python3
"""Stream fixed-type Deep Potential data to Extended XYZ without fabricating labels."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Dict

from ..utils import write_new_json
from .manifest import _read_type_metadata, discover_groups


def _finite(array):
    # Avoid materializing a boolean tensor for an entire memory-mapped dataset.
    import numpy as np

    step = max(1, (1 << 20) // (array.size // len(array)))
    return all(np.isfinite(array[i:i + step]).all() for i in range(0, len(array), step))


def _load_array(folder, name, shapes, *, optional=False):
    import numpy as np

    path = folder / (name + ".npy")
    if not path.is_file():
        if optional and not path.exists() and not path.is_symlink():
            return None
        raise ValueError(f"Missing {path}")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(array, np.ndarray):
        raise ValueError(f"Expected NPY array: {path}")
    if array.shape not in shapes:
        raise ValueError(f"Invalid shape {array.shape} for {path}, expected one of {shapes}")
    if array.dtype.kind not in "fiu" or not _finite(array):
        raise ValueError(f"Invalid or non-finite values in {path}")
    return array


def _write_set(stream, folder, species, periodic):
    import numpy as np

    if (folder / "real_atom_types.npy").exists():
        raise ValueError(f"Mixed-type datasets are not supported: {folder}")

    coord_path = folder / "coord.npy"
    if not coord_path.is_file():
        raise ValueError(f"Missing {coord_path}")
    coord = np.load(coord_path, mmap_mode="r", allow_pickle=False)
    natoms = len(species)
    if (not isinstance(coord, np.ndarray) or not natoms or coord.ndim < 2 or not len(coord)
            or coord.shape[1:] not in ((natoms * 3,), (natoms, 3))
            or coord.dtype.kind not in "fiu" or not _finite(coord)):
        raise ValueError(f"Invalid, empty or non-finite coordinates: {coord_path}")

    frames = len(coord)
    positions = coord.reshape(frames, natoms, 3)
    forces = _load_array(folder, "force", [coord.shape]).reshape(positions.shape)
    tensors = [(frames, 9), (frames, 3, 3)]
    box = _load_array(folder, "box", tensors, optional=not periodic)
    energy = _load_array(folder, "energy", [(frames,), (frames, 1)], optional=True)
    virial = _load_array(folder, "virial", tensors, optional=True)

    for i in range(frames):
        header = ["config_type=dpdata_to_extxyz", 'pbc="T T T"' if periodic else 'pbc="F F F"']
        if energy is not None:
            header.append(f"energy={energy.reshape(-1)[i]}")
        for label, array in (("virial", virial), ("Lattice", box)):
            if array is not None:
                values = " ".join(map(str, array[i].reshape(-1).tolist()))
                header.append(f'{label}="{values}"')
        header.append("Properties=species:S:1:pos:R:3:force:R:3")
        stream.write(f"{natoms}\n" + " ".join(header) + "\n")
        for atom, position, force in zip(species, positions[i], forces[i]):
            stream.write(" ".join(map(str, (atom, *position, *force))) + "\n")
    return frames, energy is not None, virial is not None


def add_dpdata_to_extxyz_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-dir", required=True, help="Fixed-type DP systems with coordinates and forces.")
    parser.add_argument("--output-xyz", default="", help="New EXTXYZ path (default: <dataset-dir>/DEEP2XYZ.xyz).")
    parser.add_argument("--summary-path", help="New JSON file (default: <output-xyz>.json or dp2xyz_summary.json for default XYZ).")


def run_dpdata_to_extxyz(args: argparse.Namespace) -> Dict[str, object]:
    dataset_dir = Path(args.dataset_dir).expanduser()
    if not dataset_dir.is_dir():
        raise ValueError(f"dataset-dir not found: {dataset_dir}")

    out_xyz = Path(args.output_xyz).expanduser() if args.output_xyz else dataset_dir / "DEEP2XYZ.xyz"
    summary_path = Path(str(out_xyz) + ".json") if args.output_xyz else dataset_dir / "dp2xyz_summary.json"
    if getattr(args, "summary_path", None):
        summary_path = Path(args.summary_path).expanduser()
    first, second = out_xyz.resolve(), summary_path.resolve()
    if first == second or first in second.parents or second in first.parents:
        raise ValueError("EXTXYZ and summary paths must be independent")
    for target in (out_xyz, summary_path):
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Output exists: {target}. Choose a new path.")

    folders = []
    for group in discover_groups([dataset_dir]):
        sets = sorted(p for p in group.glob("set.*") if p.is_dir())
        if not sets:
            raise ValueError(f"No set.* directories found under: {group}")
        folders.extend(sets)
    species = {}
    frames = with_energy = with_virial = 0
    for target in (out_xyz, summary_path):
        target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_xyz.parent) as staging:
        xyz = Path(staging) / "frames.xyz"
        with xyz.open("w", encoding="utf-8") as stream:
            for folder in folders:
                root = folder.parent
                if root not in species:
                    metadata = _read_type_metadata(root)
                    species[root] = [metadata["type_map"][i] for i in metadata["types"]]
                count, has_energy, has_virial = _write_set(
                    stream, folder, species[root], periodic=not (root / "nopbc").is_file()
                )
                frames += count
                if has_energy:
                    with_energy += count
                if has_virial:
                    with_virial += count
        summary = {
            "dataset_dir": str(dataset_dir),
            "dataset_roots_used": list(map(str, species)),
            "set_dirs_used": len(folders),
            "frames_written": frames,
            "frames_with_energy": with_energy,
            "frames_with_virial": with_virial,
            "output_xyz": str(out_xyz),
            "summary_path": str(summary_path),
        }
        # Publish complete files only. Hard links never replace a concurrent writer.
        os.link(xyz, out_xyz)
        try:
            write_new_json(summary_path, summary)
        except BaseException:
            if out_xyz.samefile(xyz):
                out_xyz.unlink()
            raise

    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_dpdata_to_extxyz_arguments(parser)
    run_dpdata_to_extxyz(parser.parse_args())


if __name__ == "__main__":
    main()
