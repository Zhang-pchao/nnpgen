"""Compare energy and force labels in two Deep Potential NPY datasets."""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


def _metrics(values) -> Dict[str, float]:
    import numpy as np

    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size == 0:
        raise ValueError("cannot calculate metrics for an empty array")
    return {
        "count": int(array.size),
        "bias": float(np.mean(array)),
        "mae": float(np.mean(np.abs(array))),
        "rmse": float(np.sqrt(np.mean(array * array))),
        "max_abs": float(np.max(np.abs(array))),
    }


def _load_types(root: Path, natoms: int) -> Tuple[List[str], List[str]]:
    type_path = root / "type.raw"
    map_path = root / "type_map.raw"
    if not type_path.is_file():
        if map_path.is_file():
            raise ValueError(f"type_map.raw without type.raw in {root}")
        return ["X"] * natoms, []
    indices = [int(value) for value in type_path.read_text(encoding="utf-8").split()]
    if len(indices) != natoms or min(indices) < 0:
        raise ValueError(f"invalid atom count or negative index in {type_path}")
    if not map_path.is_file():
        return [f"type_{index}" for index in indices], []
    names = map_path.read_text(encoding="utf-8").split()
    if len(names) != len(set(names)) or max(indices) >= len(names):
        raise ValueError(f"duplicate or missing element names in {map_path}")
    return [names[index] for index in indices], names


def _read_array(path: Path):
    import numpy as np

    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.dtype.kind not in "fiu" or not array.size or not np.isfinite(array).all():
        raise ValueError(f"expected a nonempty, finite real array in {path}")
    return array


def _load_dataset(root: Path) -> Dict[str, object]:
    import numpy as np

    root = Path(root).expanduser().resolve()
    sets = sorted(p for p in root.glob("set.*") if p.is_dir())
    if len(sets) != 1:
        raise ValueError(f"expected exactly one set.* directory in {root}, found {len(sets)}")
    source = sets[0]
    if (source / "real_atom_types.npy").exists():
        raise ValueError(f"mixed-type labels require a fixed-order export before comparison: {source}")
    energy = _read_array(source / "energy.npy")
    if energy.ndim != 1 and not (energy.ndim == 2 and energy.shape[1] == 1):
        raise ValueError(f"expected one energy per frame in {source}, found {energy.shape}")
    frames = energy.size
    force = _read_array(source / "force.npy")
    if (force.ndim not in (2, 3) or force.shape[0] != frames or force.shape[-1] % 3
            or (force.ndim == 3 and force.shape[-1] != 3)):
        raise ValueError(f"expected forces with shape ({frames}, 3*N) or ({frames}, N, 3) in {source}")
    force = np.asarray(force, dtype=float).reshape(frames, -1, 3)
    natoms = force.shape[1]
    elements, type_map = _load_types(root, natoms)
    result = {
        "root": root,
        "set": source.name,
        "energy": np.asarray(energy, dtype=float).reshape(frames),
        "force": force,
        "natoms": natoms,
        "elements": elements,
        "type_map": type_map,
    }
    if (source / "coord.npy").is_file():
        coord = _read_array(source / "coord.npy")
        if coord.shape not in ((frames, natoms * 3), force.shape):
            raise ValueError(f"coord.npy shape {coord.shape} does not match forces in {source}")
        result["coord"] = coord.reshape(force.shape)
    if (source / "box.npy").is_file():
        box = _read_array(source / "box.npy")
        if box.shape not in ((9,), (3, 3), (1, 9), (1, 3, 3), (frames, 9), (frames, 3, 3)):
            raise ValueError(f"expected a single cell or one cell per frame in {source}, found {box.shape}")
        result["box"] = np.broadcast_to(box.reshape(-1, 3, 3), (frames, 3, 3))
    return result


def _check_alignment(reference, prediction, atol, require_geometry):
    import numpy as np

    if not math.isfinite(atol) or atol < 0:
        raise ValueError("geometry-atol must be finite and non-negative")
    checked, unverified, differences = [], [], {}
    if reference["type_map"] and prediction["type_map"]:
        checked.append("elements")
    else:
        unverified.append("elements")
    for field in ("coord", "box"):
        if field not in reference or field not in prediction:
            unverified.append(field)
            if require_geometry:
                raise ValueError(f"--require-geometry needs {field}.npy in both datasets")
            continue
        delta = np.abs(np.subtract(reference[field], prediction[field], dtype=float))
        frame = int(delta.reshape(delta.shape[0], -1).max(axis=1).argmax())
        maximum = float(delta[frame].max())
        if maximum > atol:
            raise ValueError(
                f"{field}.npy mismatch at frame {frame} (zero-based): maximum difference "
                f"{maximum:.8g} angstrom exceeds {atol:.8g}. Check frame order, atom order and wrapping."
            )
        checked.append(field)
        differences[field] = maximum
    return {
        "checked": checked,
        "unverified": unverified,
        "geometry_atol_A": atol,
        "max_abs_difference_A": differences,
        "method": "Index-wise comparison in Cartesian coordinates. No reordering or periodic wrapping.",
    }


def _write_tsv(path: Path, rows: List[Dict[str, object]], columns: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare_label_datasets(
    reference_root: Path,
    prediction_root: Path,
    output_dir: Path,
    reference_name: str = "reference",
    prediction_name: str = "prediction",
    plot: bool = False,
    *,
    geometry_atol: float = 1e-6,
    require_geometry: bool = False,
) -> Dict[str, object]:
    """Compare raw and zero-aligned energies plus force components and vectors."""

    import numpy as np

    output_dir = Path(output_dir).expanduser().absolute()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"choose a new comparison directory: {output_dir}")
    reference = _load_dataset(reference_root)
    prediction = _load_dataset(prediction_root)
    if reference["natoms"] != prediction["natoms"]:
        raise ValueError("reference and prediction atom counts differ")
    if reference["elements"] != prediction["elements"]:
        raise ValueError("reference and prediction atom element orders differ")
    ref_energy = reference["energy"]
    pred_energy = prediction["energy"]
    ref_force = reference["force"]
    pred_force = prediction["force"]
    if ref_energy.shape != pred_energy.shape or ref_force.shape != pred_force.shape:
        raise ValueError("reference and prediction array shapes differ")

    alignment = _check_alignment(reference, prediction, geometry_atol, require_geometry)
    natoms = int(reference["natoms"])
    raw_energy_error = pred_energy - ref_energy
    mean_offset = float(np.mean(raw_energy_error))
    centered_energy_error = raw_energy_error - mean_offset
    first_relative_error = (pred_energy - pred_energy[0]) - (ref_energy - ref_energy[0])
    force_error = pred_force - ref_force
    vector_error = np.sqrt(np.sum(force_error * force_error, axis=2))

    raw_metrics = _metrics(raw_energy_error)
    centered_metrics = _metrics(centered_energy_error)
    first_metrics = _metrics(first_relative_error)
    for metrics in (raw_metrics, centered_metrics, first_metrics):
        metrics["mae_meV_per_atom"] = metrics["mae"] * 1000.0 / natoms
        metrics["rmse_meV_per_atom"] = metrics["rmse"] * 1000.0 / natoms

    result: Dict[str, object] = {
        "schema": "nnpgen.label-comparison.v1",
        "alignment": alignment,
        "reference": {"name": reference_name, "root": str(reference["root"]), "set": reference["set"]},
        "prediction": {"name": prediction_name, "root": str(prediction["root"]), "set": prediction["set"]},
        "frames": int(ref_energy.size),
        "natoms": natoms,
        "energy": {
            "units": "eV",
            "prediction_minus_reference_mean_offset_eV": mean_offset,
            "raw_total": raw_metrics,
            "mean_offset_removed": centered_metrics,
            "relative_to_first_frame": first_metrics,
        },
        "force_component": {"units": "eV/angstrom", **_metrics(force_error)},
        "force_vector_norm": {"units": "eV/angstrom", **_metrics(vector_error)},
        "force_by_element": {},
    }
    elements = list(reference["elements"])
    for element in sorted(set(elements)):
        indices = [index for index, value in enumerate(elements) if value == element]
        result["force_by_element"][element] = {
            "atoms_per_frame": len(indices),
            **_metrics(force_error[:, indices, :]),
        }

    frame_rows: List[Dict[str, object]] = []
    for index in range(ref_energy.size):
        per_frame_force = _metrics(force_error[index])
        frame_rows.append(
            {
                "frame_index": index,
                "reference_energy_eV": "{0:.16g}".format(ref_energy[index]),
                "prediction_energy_eV": "{0:.16g}".format(pred_energy[index]),
                "raw_energy_error_eV": "{0:.16g}".format(raw_energy_error[index]),
                "mean_offset_removed_energy_error_eV": "{0:.16g}".format(centered_energy_error[index]),
                "relative_to_first_energy_error_eV": "{0:.16g}".format(first_relative_error[index]),
                "force_component_mae_eV_per_A": "{0:.16g}".format(per_frame_force["mae"]),
                "force_component_rmse_eV_per_A": "{0:.16g}".format(per_frame_force["rmse"]),
                "force_component_max_abs_eV_per_A": "{0:.16g}".format(per_frame_force["max_abs"]),
            }
        )
    contents = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        _write_tsv(stage / "frame_metrics.tsv", frame_rows, list(frame_rows[0]))
        (stage / "metrics.json").write_text(contents, encoding="utf-8")
        if plot:
            _plot_parity(stage, ref_energy, pred_energy, ref_force, pred_force, reference_name, prediction_name)
        stage.rename(output_dir)
    return result


def _plot_parity(output_dir, ref_energy, pred_energy, ref_force, pred_force, reference_name, prediction_name):
    import numpy as np
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("plotting requires the nnpgen[plot] extra") from exc
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    try:
        ref_relative = ref_energy - ref_energy[0]
        pred_relative = pred_energy - pred_energy[0]
        energy_min = float(min(np.min(ref_relative), np.min(pred_relative)))
        energy_max = float(max(np.max(ref_relative), np.max(pred_relative)))
        if math.isclose(energy_min, energy_max):
            energy_min -= 1.0
            energy_max += 1.0
        axes[0].scatter(ref_relative, pred_relative, s=18)
        axes[0].plot([energy_min, energy_max], [energy_min, energy_max], "--", color="0.4")
        axes[0].set_xlabel("{0} relative energy (eV)".format(reference_name))
        axes[0].set_ylabel("{0} relative energy (eV)".format(prediction_name))
        axes[1].scatter(ref_force.reshape(-1), pred_force.reshape(-1), s=3, alpha=0.5)
        force_min = float(min(np.min(ref_force), np.min(pred_force)))
        force_max = float(max(np.max(ref_force), np.max(pred_force)))
        axes[1].plot([force_min, force_max], [force_min, force_max], "--", color="0.4")
        axes[1].set_xlabel("{0} force (eV/angstrom)".format(reference_name))
        axes[1].set_ylabel("{0} force (eV/angstrom)".format(prediction_name))
        fig.tight_layout()
        fig.savefig(str(output_dir / "energy_force_parity.png"), dpi=300)
    finally:
        plt.close(fig)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--reference-root", type=Path, required=True, help="Reference DP NPY dataset.")
    parser.add_argument("--prediction-root", type=Path, required=True, help="Prediction DP NPY dataset.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New comparison report directory.")
    parser.add_argument("--reference-name", default="reference")
    parser.add_argument("--prediction-name", default="prediction")
    parser.add_argument("--geometry-atol", type=float, default=1e-6,
                        help="Absolute tolerance in angstrom for available coordinates and boxes (default: 1e-6).")
    parser.add_argument("--require-geometry", action="store_true",
                        help="Require coordinates and boxes in both datasets. Otherwise missing fields are unverified.")
    parser.add_argument("--plot", action="store_true", help="Write an energy/force parity PNG.")


def run(args: argparse.Namespace) -> Dict[str, object]:
    report = compare_label_datasets(
        reference_root=args.reference_root,
        prediction_root=args.prediction_root,
        output_dir=args.output_dir,
        reference_name=args.reference_name,
        prediction_name=args.prediction_name,
        plot=args.plot,
        geometry_atol=args.geometry_atol,
        require_geometry=args.require_geometry,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Compare energy and force labels in two DP NPY datasets.")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
