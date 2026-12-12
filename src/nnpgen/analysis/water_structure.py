"""Extract interpretable water structure and hydrogen-bond features.

The routines operate on DeepMD NPY systems and use the minimum-image
convention for general 3x3 periodic cells.  Hydrogen ownership is assigned to
the nearest oxygen in each frame.  The resulting neutral/ion-pair labels are
geometric labels and are not electronic charge assignments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    import numpy as np

STATE_NAMES = ("neutral_like", "single_ion_pair", "other")


def minimum_image(delta: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Return minimum-image displacements for a cell stored as row vectors."""
    import numpy as np

    delta = np.asarray(delta, dtype=float)
    cell = np.asarray(cell, dtype=float).reshape(3, 3)
    from ase.geometry import find_mic

    if not np.isfinite(cell).all() or abs(np.linalg.det(cell)) < 1e-12:
        raise ValueError("cell must be finite and nonsingular")
    shape = delta.shape
    return find_mic(delta.reshape(-1, 3), cell, pbc=True)[0].reshape(shape)


def classify_coordination(counts: np.ndarray) -> int:
    """Classify nearest-oxygen H counts as neutral, one ion pair, or other."""
    import numpy as np

    counts = np.asarray(counts, dtype=int)
    if np.all(counts == 2):
        return 0
    if (
        np.count_nonzero(counts == 1) == 1
        and np.count_nonzero(counts == 3) == 1
        and np.count_nonzero(counts == 2) == len(counts) - 2
    ):
        return 1
    return 2


def _largest_component_size(nnodes: int, edges: set[tuple[int, int]]) -> int:
    import numpy as np

    parent = np.arange(nnodes, dtype=int)
    size = np.ones(nnodes, dtype=int)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for first, second in edges:
        a, b = find(first), find(second)
        if a == b:
            continue
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]
    return int(max(size[find(i)] for i in range(nnodes)))


def analyze_frame(
    coords: np.ndarray,
    cell: np.ndarray,
    oxygen_indices: np.ndarray,
    hydrogen_indices: np.ndarray,
    *,
    oo_cutoff: float = 3.5,
    angle_cutoff_deg: float = 150.0,
) -> dict[str, object]:
    """Analyze one periodic water frame."""
    import numpy as np

    coords = np.asarray(coords, dtype=float)
    if not np.isfinite(oo_cutoff) or oo_cutoff <= 0 or not 0 < angle_cutoff_deg <= 180:
        raise ValueError("invalid hydrogen-bond cutoffs")
    oxygen_indices = np.asarray(oxygen_indices, dtype=int)
    hydrogen_indices = np.asarray(hydrogen_indices, dtype=int)
    if not oxygen_indices.size or not hydrogen_indices.size or np.intersect1d(oxygen_indices, hydrogen_indices).size:
        raise ValueError("nonempty disjoint oxygen/hydrogen selections are required")
    oxygen = coords[np.asarray(oxygen_indices, dtype=int)]
    hydrogen = coords[np.asarray(hydrogen_indices, dtype=int)]
    if not np.isfinite(coords).all() or not np.isfinite(cell).all():
        raise ValueError("coordinates and cell must be finite")

    h_to_o = minimum_image(
        hydrogen[:, None, :] - oxygen[None, :, :], cell
    )
    h_to_o_distance = np.linalg.norm(h_to_o, axis=-1)
    owner = np.argmin(h_to_o_distance, axis=1)
    nearest_oh = h_to_o_distance[np.arange(len(hydrogen)), owner]
    if np.any(nearest_oh <= 0):
        raise ValueError("overlapping oxygen/hydrogen positions")
    coordination = np.bincount(owner, minlength=len(oxygen))
    state = classify_coordination(coordination)

    o_to_o = minimum_image(oxygen[None, :, :] - oxygen[:, None, :], cell)
    oo_distance = np.linalg.norm(o_to_o, axis=-1)
    angle_cos_limit = np.cos(np.deg2rad(angle_cutoff_deg))
    directed_edges: set[tuple[int, int]] = set()
    for h_index, donor in enumerate(owner):
        donor = int(donor)
        candidates = np.flatnonzero(
            (np.arange(len(oxygen)) != donor)
            & (oo_distance[donor] <= oo_cutoff)
        )
        if candidates.size == 0:
            continue
        h_position = hydrogen[h_index]
        h_to_donor = minimum_image(oxygen[donor] - h_position, cell)
        h_to_acceptor = minimum_image(oxygen[candidates] - h_position, cell)
        denominator = np.linalg.norm(h_to_donor) * np.linalg.norm(
            h_to_acceptor, axis=1
        )
        cos_angle = (h_to_acceptor @ h_to_donor) / denominator
        for acceptor in candidates[cos_angle <= angle_cos_limit]:
            directed_edges.add((donor, int(acceptor)))

    donor_degree = np.zeros(len(oxygen), dtype=int)
    acceptor_degree = np.zeros(len(oxygen), dtype=int)
    for donor, acceptor in directed_edges:
        donor_degree[donor] += 1
        acceptor_degree[acceptor] += 1
    undirected_edges = {
        (min(donor, acceptor), max(donor, acceptor))
        for donor, acceptor in directed_edges
    }

    return {
        "nearest_oh": nearest_oh,
        "owner": owner,
        "coordination": coordination,
        "state": state,
        "hb_edges": len(directed_edges),
        "donor_degree": donor_degree,
        "acceptor_degree": acceptor_degree,
        "largest_component": _largest_component_size(
            len(oxygen), undirected_edges
        ),
    }


def _set_directories(path: Path) -> list[Path]:
    directories = sorted(
        item
        for item in path.glob("set.*")
        if item.is_dir()
    )
    if not directories:
        raise FileNotFoundError(f"no DeepMD set.* directories under {path}")
    return directories


def _iter_frames(
    path: Path, natoms: int, max_frames: int | None
) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    import numpy as np

    emitted = 0
    for set_directory in _set_directories(path):
        coords = np.load(set_directory / "coord.npy", mmap_mode="r")
        boxes = np.load(set_directory / "box.npy", mmap_mode="r")
        if (coords.shape[1:] not in ((natoms * 3,), (natoms, 3)) or not len(coords)
                or boxes.shape[1:] not in ((9,), (3, 3))
                or coords.dtype.kind not in "iuf" or boxes.dtype.kind not in "iuf"):
            raise ValueError(f"invalid coord/box shape or type in {set_directory}")
        coords = coords.reshape(-1, natoms, 3)
        boxes = boxes.reshape(-1, 3, 3)
        if len(boxes) == 1 and len(coords) > 1:
            boxes = np.broadcast_to(boxes, (len(coords), 3, 3))
        if len(coords) != len(boxes):
            raise ValueError(f"coord/box frame mismatch in {set_directory}")
        for coord, box in zip(coords, boxes):
            yield np.asarray(coord, dtype=float), np.asarray(box, dtype=float)
            emitted += 1
            if max_frames is not None and emitted >= max_frames:
                return


def extract_system(
    path: Path,
    output: Path,
    *,
    source_id: str,
    group: str,
    oxygen_type: int,
    hydrogen_type: int,
    expected_frames: int | None = None,
    max_frames: int | None = None,
    oo_cutoff: float = 3.5,
    angle_cutoff_deg: float = 150.0,
) -> dict[str, object]:
    """Extract O-H and hydrogen-bond features from one DeepMD NPY system."""
    import numpy as np

    if max_frames is not None and max_frames <= 0:
        raise ValueError("max_frames must be positive")
    if oxygen_type == hydrogen_type:
        raise ValueError("oxygen and hydrogen types must differ")
    output = Path(output)
    if output.suffix != ".npz":
        raise ValueError("output must have .npz suffix")
    if any(p.exists() or p.is_symlink() for p in (output, output.with_suffix(".json"))):
        raise FileExistsError(output)
    path = path.resolve()
    tokens = (path / "type.raw").read_text().split()
    if not tokens or any(not x.isascii() or not x.isdigit() for x in tokens):
        raise ValueError("type.raw requires nonnegative integer indices")
    atom_types = np.asarray(tokens, dtype=int)
    oxygen_indices = np.flatnonzero(atom_types == oxygen_type)
    hydrogen_indices = np.flatnonzero(atom_types == hydrogen_type)
    if oxygen_indices.size == 0 or hydrogen_indices.size == 0:
        raise ValueError("oxygen or hydrogen type is absent")

    oh_frames: list[np.ndarray] = []
    state: list[int] = []
    hb_edges: list[int] = []
    largest_component: list[int] = []
    donor_mean: list[float] = []
    acceptor_mean: list[float] = []
    volumes: list[float] = []
    coordination_hist = np.zeros(6, dtype=np.int64)

    for coords, cell in _iter_frames(path, len(atom_types), max_frames):
        result = analyze_frame(
            coords,
            cell,
            oxygen_indices,
            hydrogen_indices,
            oo_cutoff=oo_cutoff,
            angle_cutoff_deg=angle_cutoff_deg,
        )
        nearest_oh = np.asarray(result["nearest_oh"], dtype=np.float32)
        coordination = np.asarray(result["coordination"], dtype=int)
        oh_frames.append(nearest_oh)
        state.append(int(result["state"]))
        hb_edges.append(int(result["hb_edges"]))
        largest_component.append(int(result["largest_component"]))
        donor_mean.append(float(np.mean(result["donor_degree"])))
        acceptor_mean.append(float(np.mean(result["acceptor_degree"])))
        volumes.append(float(abs(np.linalg.det(cell))))
        coordination_hist += np.bincount(
            np.minimum(coordination, 5), minlength=6
        )[:6]

    if not oh_frames:
        raise ValueError(f"no frames found in {path}")
    if (
        expected_frames is not None
        and max_frames is None
        and len(oh_frames) != expected_frames
    ):
        raise ValueError(
            f"expected {expected_frames} frames, found {len(oh_frames)}"
        )

    oh = np.asarray(oh_frames, dtype=np.float32)
    state_array = np.asarray(state, dtype=np.int8)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        nearest_oh=oh,
        state=state_array,
        hb_edges=np.asarray(hb_edges, dtype=np.int64),
        largest_component=np.asarray(largest_component, dtype=np.int64),
        donor_mean=np.asarray(donor_mean, dtype=np.float32),
        acceptor_mean=np.asarray(acceptor_mean, dtype=np.float32),
        volume=np.asarray(volumes, dtype=np.float32),
        n_oxygen=np.asarray([len(oxygen_indices)], dtype=np.int64),
        n_hydrogen=np.asarray([len(hydrogen_indices)], dtype=np.int64),
    )

    state_counts = {
        name: int(np.count_nonzero(state_array == code))
        for code, name in enumerate(STATE_NAMES)
    }
    quantiles = {
        str(q): float(np.quantile(oh, q))
        for q in (0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0)
    }
    summary = {
        "status": "PASS",
        "source_id": source_id,
        "group": group,
        "path": str(path),
        "output": str(output.resolve()),
        "frames": len(oh_frames),
        "natoms": int(len(atom_types)),
        "oxygen_atoms": int(len(oxygen_indices)),
        "hydrogen_atoms": int(len(hydrogen_indices)),
        "stoichiometric_neutrality": bool(
            len(hydrogen_indices) == 2 * len(oxygen_indices)
        ),
        "state_counts": state_counts,
        "nearest_oh_quantiles_A": quantiles,
        "hydrogen_bond_definition": {
            "oo_cutoff_A": oo_cutoff,
            "minimum_O_H_O_angle_deg": angle_cutoff_deg,
        },
        "coordination_histogram_0_1_2_3_4_ge5": coordination_hist.tolist(),
    }
    output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract = subparsers.add_parser("extract", prog="nnpgen analysis water-extract")
    extract.add_argument("--path", type=Path, required=True)
    extract.add_argument("--output", type=Path, required=True)
    extract.add_argument("--source-id", required=True)
    extract.add_argument("--group", required=True)
    extract.add_argument("--oxygen-type", type=int, required=True)
    extract.add_argument("--hydrogen-type", type=int, required=True)
    extract.add_argument("--expected-frames", type=int)
    extract.add_argument("--max-frames", type=int)
    extract.add_argument("--oo-cutoff", type=float, default=3.5)
    extract.add_argument("--angle-cutoff-deg", type=float, default=150.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "extract":
        summary = extract_system(
            arguments.path,
            arguments.output,
            source_id=arguments.source_id,
            group=arguments.group,
            oxygen_type=arguments.oxygen_type,
            hydrogen_type=arguments.hydrogen_type,
            expected_frames=arguments.expected_frames,
            max_frames=arguments.max_frames,
            oo_cutoff=arguments.oo_cutoff,
            angle_cutoff_deg=arguments.angle_cutoff_deg,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    raise AssertionError(arguments.command)


if __name__ == "__main__":
    raise SystemExit(main())
