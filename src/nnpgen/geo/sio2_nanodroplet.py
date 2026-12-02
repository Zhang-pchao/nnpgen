"""Build alpha-SiO2 slab systems with a spherical pure-water nanodroplet.

The droplet is represented by a full sphere in vacuum. Its geometric bottom
is placed at a requested distance above the SiO2 surface, while Packmol keeps
all water atoms away from the slab and from one another.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from ase import Atoms
from ase.build import make_supercell
from ase.io import read, write


AVOGADRO = 6.02214076e23
H2O_MOLAR_MASS_G_MOL = 18.01528
CELL_ZERO_TOLERANCE = 1.0e-5


@dataclass
class DropletGeometry:
    area_xy: float
    slab_bottom_z: float
    slab_top_z: float
    droplet_base_z: float
    droplet_top_z: float
    droplet_radius: float
    droplet_center_z: float
    droplet_center_u: float
    droplet_center_v: float
    droplet_volume_a3: float
    water_volume_a3: float


def molecules_per_a3(density_kg_m3: float, molar_mass_g_mol: float) -> float:
    """Return molecules per Angstrom^3 for density in kg m^-3."""

    return (density_kg_m3 * 1.0e-27) / (molar_mass_g_mol / AVOGADRO)


def sphere_volume(radius: float) -> float:
    return 4.0 * math.pi * float(radius) ** 3 / 3.0


def add_sio2_nanodroplet_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source-slab", type=Path, required=True, help="Input alpha-SiO2 slab extxyz.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for generated outputs.")
    parser.add_argument("--output-prefix", default="sio2_nanodroplet", help="Output filename prefix.")
    parser.add_argument("--template-dir", type=Path, required=True, help="Directory containing H2O.xyz.")

    parser.add_argument("--repeat-a", type=int, default=1, help="ASE repeat count along cell vector a.")
    parser.add_argument("--repeat-b", type=int, default=1, help="ASE repeat count along cell vector b.")
    parser.add_argument(
        "--orthorhombic-hex120-supercell",
        action="store_true",
        help="Use new vectors repeat_a*a and repeat_b*(a+2b) for 120-degree alpha-SiO2 cells.",
    )
    parser.add_argument("--target-bottom-z", type=float, default=5.0, help="Shift slab so min z equals this value.")
    parser.add_argument("--droplet-bottom-gap", type=float, default=5.0, help="Geometric droplet bottom gap above slab top.")
    parser.add_argument("--droplet-radius", type=float, default=25.0, help="Full spherical droplet radius in Angstrom.")
    parser.add_argument("--top-buffer", type=float, default=50.0, help="Empty z buffer above the droplet.")
    parser.add_argument("--droplet-center-u", type=float, default=0.5, help="Droplet center fractional u coordinate.")
    parser.add_argument("--droplet-center-v", type=float, default=0.5, help="Droplet center fractional v coordinate.")

    parser.add_argument("--h2o-count", type=int, default=None, help="Explicit H2O molecule count.")
    parser.add_argument("--h2o-density-kg-m3", type=float, default=1000.0, help="Density for automatic H2O count.")
    parser.add_argument("--buffer-xy", type=float, default=1.3, help="Cartesian XY edge buffer in Angstrom.")
    parser.add_argument("--min-slab-distance", type=float, default=2.3, help="Minimum inserted atom to slab atom distance.")
    parser.add_argument("--min-inserted-distance", type=float, default=2.3, help="Minimum distance among inserted water atoms.")
    parser.add_argument("--packmol-bin", default="packmol", help="Packmol executable.")
    parser.add_argument("--packmol-tolerance", type=float, default=None, help="Defaults to the larger requested minimum distance.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--estimate-only", action="store_true", help="Write geometry/count summary without inserting water.")
    parser.add_argument("--type-map", default="", help="Comma-separated LAMMPS element order; default is sorted present elements.")
    parser.add_argument("--skip-lammps-data", action="store_true", help="Do not write ASE LAMMPS atomic data.")
    parser.add_argument("--write-run-scripts", action="store_true", help="Write reusable shell and SLURM scripts.")
    parser.add_argument("--run-script-dir", type=Path, default=None, help="Directory for reusable run scripts.")
    parser.add_argument("--slurm-script-dir", type=Path, default=None, help="Directory for generated SLURM scripts.")
    parser.add_argument("--log-dir", type=Path, default=None, help="Directory for build and SLURM logs.")
    parser.add_argument("--conda-env", default=os.environ.get("NNPGEN_CONDA_ENV", "mace_ase_2"))
    parser.add_argument("--repo-root", type=Path, default=Path.cwd(), help="nnpgen repository root.")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a SiO2 slab plus a spherical pure-water nanodroplet.")
    add_sio2_nanodroplet_arguments(parser)
    return parser.parse_args(argv)


def read_first_frame(path: Path) -> Atoms:
    atoms = read(str(path), index=0)
    if not isinstance(atoms, Atoms):
        raise TypeError(f"Expected one Atoms frame from {path}")
    return atoms


def point_from_uvz(cell: np.ndarray, u: float, v: float, z: float) -> np.ndarray:
    base = float(u) * cell[0] + float(v) * cell[1]
    c_z = float(cell[2, 2])
    if abs(c_z) < 1.0e-12:
        raise ValueError("The c vector must have a non-zero z component")
    w = (float(z) - float(base[2])) / c_z
    return base + w * cell[2]


def prepare_slab(args: argparse.Namespace) -> Atoms:
    if args.repeat_a < 1 or args.repeat_b < 1:
        raise ValueError("--repeat-a and --repeat-b must be positive integers")
    slab = read_first_frame(args.source_slab).copy()
    if len(slab) == 0:
        raise ValueError("A droplet interface requires a non-empty source slab")

    if args.orthorhombic_hex120_supercell:
        matrix = np.array(
            [
                [int(args.repeat_a), 0, 0],
                [int(args.repeat_b), 2 * int(args.repeat_b), 0],
                [0, 0, 1],
            ],
            dtype=int,
        )
        slab = make_supercell(slab, matrix, wrap=True)
    else:
        slab = slab.repeat((args.repeat_a, args.repeat_b, 1))

    cell = np.array(slab.cell.array, dtype=float)
    cell[np.abs(cell) < CELL_ZERO_TOLERANCE] = 0.0
    slab.set_cell(cell, scale_atoms=False)
    slab.set_pbc([True, True, True])

    positions = slab.get_positions()
    positions[:, 2] += float(args.target_bottom_z) - float(np.min(positions[:, 2]))
    slab.set_positions(positions)

    slab_top_z = float(np.max(slab.get_positions()[:, 2]))
    droplet_top_z = slab_top_z + float(args.droplet_bottom_gap) + 2.0 * float(args.droplet_radius)
    target_cz = droplet_top_z + float(args.top_buffer)
    cell = np.array(slab.cell.array, dtype=float)
    if target_cz <= 0.0 or abs(float(cell[2, 2])) < 1.0e-12:
        raise ValueError("The slab cell must have a positive z extent")
    cell[2, :] *= target_cz / float(cell[2, 2])
    slab.set_cell(cell, scale_atoms=False)
    return slab


def build_geometry(slab: Atoms, args: argparse.Namespace) -> DropletGeometry:
    if float(args.droplet_radius) <= 0.0:
        raise ValueError("--droplet-radius must be positive")
    if float(args.droplet_bottom_gap) < 0.0:
        raise ValueError("--droplet-bottom-gap must be non-negative")
    cell = np.array(slab.cell.array, dtype=float)
    area_xy = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    if area_xy <= 0.0:
        raise ValueError("Invalid xy cell area")

    positions = slab.get_positions()
    slab_bottom_z = float(np.min(positions[:, 2]))
    slab_top_z = float(np.max(positions[:, 2]))
    radius = float(args.droplet_radius)
    base_z = slab_top_z + float(args.droplet_bottom_gap)
    top_z = base_z + 2.0 * radius
    center_u = float(args.droplet_center_u) % 1.0
    center_v = float(args.droplet_center_v) % 1.0
    center_z = base_z + radius
    center = point_from_uvz(cell, center_u, center_v, center_z)

    buffer_xy = float(args.buffer_xy)
    x_len = float(np.linalg.norm(cell[0]))
    y_len = float(np.linalg.norm(cell[1]))
    if center[0] - radius < buffer_xy or center[0] + radius > x_len - buffer_xy:
        raise ValueError("The droplet does not fit inside the x cell with --buffer-xy")
    if center[1] - radius < buffer_xy or center[1] + radius > y_len - buffer_xy:
        raise ValueError("The droplet does not fit inside the y cell with --buffer-xy")

    volume = sphere_volume(radius)
    return DropletGeometry(
        area_xy=area_xy,
        slab_bottom_z=slab_bottom_z,
        slab_top_z=slab_top_z,
        droplet_base_z=base_z,
        droplet_top_z=top_z,
        droplet_radius=radius,
        droplet_center_z=center_z,
        droplet_center_u=center_u,
        droplet_center_v=center_v,
        droplet_volume_a3=volume,
        water_volume_a3=volume,
    )


def resolve_counts(args: argparse.Namespace, geometry: DropletGeometry) -> Dict[str, int]:
    count = args.h2o_count
    if count is None:
        count = int(round(geometry.water_volume_a3 * molecules_per_a3(args.h2o_density_kg_m3, H2O_MOLAR_MASS_G_MOL)))
    if int(count) < 0:
        raise ValueError("--h2o-count must be non-negative")
    return {"H2O": int(count)}


def load_h2o_template(template_dir: Path) -> Atoms:
    path = template_dir / "H2O.xyz"
    if not path.exists():
        raise FileNotFoundError(f"Missing H2O template: {path}")
    atoms = read_first_frame(path).copy()
    atoms.set_positions(atoms.get_positions() - atoms.get_center_of_mass())
    return atoms


def packmol_box_bounds(slab: Atoms, geometry: DropletGeometry, args: argparse.Namespace) -> tuple[float, float, float, float, float, float]:
    cell = np.array(slab.cell.array, dtype=float)
    xlo = float(args.buffer_xy)
    ylo = float(args.buffer_xy)
    xhi = float(np.linalg.norm(cell[0])) - float(args.buffer_xy)
    yhi = float(np.linalg.norm(cell[1])) - float(args.buffer_xy)
    return xlo, ylo, geometry.droplet_base_z, xhi, yhi, geometry.droplet_top_z


def run_packmol_placement(
    slab: Atoms,
    geometry: DropletGeometry,
    count: int,
    args: argparse.Namespace,
) -> tuple[Atoms, Dict[str, int]]:
    cell = np.array(slab.cell.array, dtype=float)
    if any(abs(float(cell[i, j])) > CELL_ZERO_TOLERANCE for i, j in ((0, 1), (1, 0), (0, 2), (1, 2), (2, 0), (2, 1))):
        raise ValueError("Packmol requires an axis-aligned orthorhombic cell")

    out_dir = args.output_dir.resolve()
    scratch = out_dir / f"{args.output_prefix}.packmol_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    output_xyz = scratch / f"{args.output_prefix}.packmol.xyz"
    input_path = scratch / "packmol.in"
    stdout_path = scratch / "packmol.out"
    slab_path = scratch / "slab.xyz"
    template_path = (args.template_dir / "H2O.xyz").resolve()
    write(str(slab_path), slab, format="xyz")

    xlo, ylo, zlo, xhi, yhi, zhi = packmol_box_bounds(slab, geometry, args)
    center = point_from_uvz(cell, geometry.droplet_center_u, geometry.droplet_center_v, geometry.droplet_center_z)
    requested_tolerance = args.packmol_tolerance
    tolerance = float(requested_tolerance) if requested_tolerance is not None else max(float(args.min_slab_distance), float(args.min_inserted_distance))
    lines = [
        f"tolerance {tolerance:.6f}",
        "filetype xyz",
        f"output {output_xyz.resolve()}",
        f"seed {int(args.seed)}",
        "",
        f"structure {slab_path.resolve()}",
        "  number 1",
        "  fixed 0. 0. 0. 0. 0. 0.",
        "end structure",
        "",
        f"structure {template_path}",
        f"  number {int(count)}",
        f"  inside sphere {center[0]:.6f} {center[1]:.6f} {center[2]:.6f} {geometry.droplet_radius:.6f}",
        f"  inside box {xlo:.6f} {ylo:.6f} {zlo:.6f} {xhi:.6f} {yhi:.6f} {zhi:.6f}",
        "end structure",
        "",
    ]
    input_path.write_text("\n".join(lines), encoding="utf-8")
    with input_path.open("r", encoding="utf-8") as stdin, stdout_path.open("w", encoding="utf-8") as stdout:
        result = subprocess.run([str(args.packmol_bin)], stdin=stdin, stdout=stdout, stderr=subprocess.STDOUT, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Packmol failed with return code {result.returncode}; see {stdout_path}")
    if not output_xyz.exists():
        raise RuntimeError(f"Packmol did not write expected output: {output_xyz}")

    combined = read_first_frame(output_xyz)
    combined.set_cell(slab.cell)
    combined.set_pbc(slab.get_pbc())
    combined.info["builder"] = "nnpgen.geo.sio2_nanodroplet"
    combined.info["placement_backend"] = "packmol"
    combined.info["requested_counts"] = json.dumps({"H2O": int(count)}, sort_keys=True)
    return combined, {"H2O": int(count)}


def lammps_specorder(symbols: Sequence[str], requested: str = "") -> List[str]:
    present = set(symbols)
    order = [v.strip() for v in requested.split(",") if v.strip()] if requested else sorted(present)
    if len(order) != len(set(order)) or present.difference(order):
        raise ValueError("type-map must be unique and cover all present elements")
    return order


def json_safe(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def write_outputs(
    combined: Optional[Atoms],
    slab: Atoms,
    geometry: DropletGeometry,
    counts: Dict[str, int],
    inserted_counts: Dict[str, int],
    args: argparse.Namespace,
) -> Dict[str, object]:
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    extxyz_path = out_dir / f"{prefix}.xyz"
    poscar_path = out_dir / f"{prefix}.POSCAR"
    data_path = out_dir / f"{prefix}.atomic.data"
    summary_path = out_dir / f"{prefix}.summary.json"
    validation_path = out_dir / f"{prefix}.validation.csv"
    specorder = lammps_specorder(combined.get_chemical_symbols() if combined is not None else slab.get_chemical_symbols(), args.type_map)
    atom_type_order = {element: i + 1 for i, element in enumerate(specorder)}

    lammps_status = "skipped"
    if combined is not None:
        write(str(extxyz_path), combined, format="extxyz")
        write(str(poscar_path), combined, format="vasp", vasp5=True, sort=False, direct=False)
        if not args.skip_lammps_data:
            try:
                write(str(data_path), combined, format="lammps-data", atom_style="atomic", masses=True, specorder=specorder)
                lammps_status = "written"
            except Exception as exc:
                lammps_status = f"failed: {exc!r}"

    requested_total_atoms = len(slab) + 3 * int(counts["H2O"])
    success = bool(args.estimate_only) or (combined is not None and inserted_counts == {"H2O": int(counts["H2O"])})
    summary: Dict[str, object] = {
        "source_slab": str(args.source_slab.resolve()),
        "output_dir": str(out_dir),
        "estimate_only": bool(args.estimate_only),
        "repeat": {"a": int(args.repeat_a), "b": int(args.repeat_b), "c": 1},
        "slab_atoms": len(slab),
        "requested_counts": counts,
        "inserted_counts": inserted_counts,
        "requested_total_atoms": requested_total_atoms,
        "final_total_atoms": len(combined) if combined is not None else None,
        "cell_lengths": [float(x) for x in slab.cell.lengths()],
        "cell_angles": [float(x) for x in slab.cell.angles()],
        "cell": [[float(v) for v in row] for row in slab.cell.array.tolist()],
        "geometry": geometry.__dict__,
        "h2o_density_kg_m3": float(args.h2o_density_kg_m3),
        "packmol_tolerance": args.packmol_tolerance if args.packmol_tolerance is not None else max(float(args.min_slab_distance), float(args.min_inserted_distance)),
        "lammps_atom_type_order": atom_type_order,
        "success": success,
        "outputs": {
            "extxyz": str(extxyz_path) if combined is not None else "",
            "poscar": str(poscar_path) if combined is not None else "",
            "lammps_data": str(data_path) if combined is not None and lammps_status == "written" else "",
            "summary": str(summary_path),
            "validation_csv": str(validation_path),
        },
        "lammps_data_status": lammps_status,
    }
    summary_path.write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with validation_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["output_prefix", "success", "slab_atoms", "requested_total_atoms", "final_total_atoms", "requested_counts", "inserted_counts", "lammps_data_status"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "output_prefix": prefix,
                "success": summary["success"],
                "slab_atoms": len(slab),
                "requested_total_atoms": requested_total_atoms,
                "final_total_atoms": summary["final_total_atoms"],
                "requested_counts": json.dumps(counts, sort_keys=True),
                "inserted_counts": json.dumps(inserted_counts, sort_keys=True),
                "lammps_data_status": lammps_status,
            }
        )
    return summary


def shell_join(items: Sequence[object]) -> str:
    return " ".join(shlex.quote(str(item)) for item in items)


def write_run_scripts(args: argparse.Namespace, argv: Sequence[str]) -> None:
    out_dir = args.output_dir.resolve()
    run_dir = (args.run_script_dir or out_dir).resolve()
    slurm_dir = (args.slurm_script_dir or out_dir).resolve()
    log_dir = (args.log_dir or out_dir).resolve()
    for directory in (run_dir, slurm_dir, log_dir):
        directory.mkdir(parents=True, exist_ok=True)
    run_path = run_dir / f"run_{args.output_prefix}.sh"
    sbatch_path = slurm_dir / f"submit_{args.output_prefix}.sbatch"
    log_path = log_dir / f"{args.output_prefix}.build.log"
    slurm_log_path = log_dir / f"{args.output_prefix}.slurm-%j.out"
    command = shell_join(["python", "-m", "nnpgen", "geo", "build-sio2-nanodroplet", *argv])
    run_path.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n\n"
        "if ! command -v module >/dev/null 2>&1 && [ -f /etc/profile.d/modules.sh ]; then source /etc/profile.d/modules.sh; fi\n"
        f"module load conda\nconda activate {shlex.quote(str(args.conda_env))}\n"
        f"export PYTHONPATH={shlex.quote(str(args.repo_root.resolve() / 'src'))}:${{PYTHONPATH:-}}\n"
        f"export PATH=$PATH:{shlex.quote(str(Path(args.packmol_bin).resolve().parent))}\n"
        f"cd {shlex.quote(str(out_dir))}\n{command} 2>&1 | tee {shlex.quote(str(log_path))}\n",
        encoding="utf-8",
    )
    sbatch_path.write_text(
        "#!/usr/bin/env bash\n#SBATCH -N 1\n#SBATCH -n 1\n#SBATCH -t 02:00:00\n"
        f"#SBATCH --job-name={args.output_prefix[:32]}\n#SBATCH --output={slurm_log_path}\n\n"
        f"cd {shlex.quote(str(out_dir))}\nbash {shlex.quote(str(run_path))}\n",
        encoding="utf-8",
    )
    os.chmod(run_path, 0o755)
    os.chmod(sbatch_path, 0o755)


def run_sio2_nanodroplet(args: argparse.Namespace, argv: Optional[Sequence[str]] = None) -> Dict[str, object]:
    slab = prepare_slab(args)
    geometry = build_geometry(slab, args)
    counts = resolve_counts(args, geometry)
    if args.estimate_only:
        summary = write_outputs(None, slab, geometry, counts, {}, args)
    else:
        load_h2o_template(args.template_dir.resolve())
        combined, inserted_counts = run_packmol_placement(slab, geometry, counts["H2O"], args)
        summary = write_outputs(combined, slab, geometry, counts, inserted_counts, args)
    if args.write_run_scripts:
        write_run_scripts(args, list(argv or []))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    run_sio2_nanodroplet(parse_args(raw_argv), raw_argv)


if __name__ == "__main__":
    main()
