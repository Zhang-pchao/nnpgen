"""Compare energy and force labels in two Deep Potential NPY datasets."""

from __future__ import annotations

import argparse
import csv
import json
import math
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
    if not type_path.is_file() or not map_path.is_file():
        return ["X"] * natoms, ["X"]
    type_map = map_path.read_text(encoding="utf-8").split()
    type_indices = [int(value) for value in type_path.read_text(encoding="utf-8").split()]
    if len(type_indices) != natoms:
        raise ValueError("type.raw atom count does not match force.npy: {0}".format(root))
    if not type_map or any(value < 0 or value >= len(type_map) for value in type_indices):
        raise ValueError("invalid type metadata: {0}".format(root))
    return [type_map[value] for value in type_indices], type_map


def _load_dataset(root: Path) -> Dict[str, object]:
    import numpy as np

    root = Path(root).expanduser().resolve()
    sets = sorted(p for p in root.glob("set.*") if p.is_dir())
    if len(sets) != 1:
        raise ValueError("compare-labels currently requires exactly one set; merge selected frames explicitly")
    set_dir = sets[0]
    energy_path = set_dir / "energy.npy"
    force_path = set_dir / "force.npy"
    if not energy_path.is_file() or not force_path.is_file():
        raise ValueError("dataset lacks set.000/energy.npy or force.npy: {0}".format(root))
    energy = np.asarray(np.load(str(energy_path)), dtype=float).reshape(-1)
    force_raw = np.asarray(np.load(str(force_path)), dtype=float)
    if force_raw.ndim < 2 or force_raw.shape[0] != energy.size:
        raise ValueError("energy and force frame counts differ: {0}".format(root))
    force = force_raw.reshape(energy.size, -1)
    if force.shape[1] % 3:
        raise ValueError("force component count is not divisible by three: {0}".format(root))
    if not energy.size or not np.isfinite(energy).all() or not np.isfinite(force).all():
        raise ValueError("labels must be nonempty and finite")
    natoms = force.shape[1] // 3
    elements, type_map = _load_types(root, natoms)
    return {
        "root": root,
        "energy": energy,
        "force": force.reshape(energy.size, natoms, 3),
        "natoms": natoms,
        "elements": elements,
        "type_map": type_map,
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
) -> Dict[str, object]:
    """Compare raw and zero-aligned energies plus force components and vectors."""

    import numpy as np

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
        "reference": {"name": reference_name, "root": str(reference["root"])},
        "prediction": {"name": prediction_name, "root": str(prediction["root"])},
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

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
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
    _write_tsv(output_dir / "frame_metrics.tsv", frame_rows, list(frame_rows[0]))
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise RuntimeError("plotting requires matplotlib") from exc
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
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
        plt.close(fig)
    return result


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--reference-root", type=Path, required=True, help="Reference DP NPY dataset.")
    parser.add_argument("--prediction-root", type=Path, required=True, help="Prediction DP NPY dataset.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Comparison report directory.")
    parser.add_argument("--reference-name", default="reference")
    parser.add_argument("--prediction-name", default="prediction")
    parser.add_argument("--plot", action="store_true", help="Write an energy/force parity PNG.")


def run(args: argparse.Namespace) -> Dict[str, object]:
    report = compare_label_datasets(
        reference_root=args.reference_root,
        prediction_root=args.prediction_root,
        output_dir=args.output_dir,
        reference_name=args.reference_name,
        prediction_name=args.prediction_name,
        plot=args.plot,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Compare energy and force labels in two DP NPY datasets.")
    add_arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
