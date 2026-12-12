"""Strict parsers for ABACUS single-point energy and force outputs."""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"


class AbacusParseError(ValueError):
    """Raised when an ABACUS output is incomplete or internally inconsistent."""


@dataclass(frozen=True)
class AbacusFrame:
    """One ABACUS single-point label in the order printed by ABACUS."""

    source: str
    converged: bool
    energy_ev: float
    cell_angstrom: List[List[float]]
    coordinates_angstrom: List[List[float]]
    forces_ev_per_angstrom: List[List[float]]
    elements: List[str]

    @property
    def natoms(self) -> int:
        return len(self.elements)


def _number(value: str) -> float:
    result = float(value.replace("D", "E").replace("d", "e"))
    if not math.isfinite(result):
        raise AbacusParseError("non-finite numeric value")
    return result


def _last_complete_block(
    lines: Sequence[str],
    marker: str,
    row_pattern: re.Pattern,
    expected_rows: int,
    value_groups: Tuple[int, int, int],
    element_group: int,
) -> Tuple[List[str], List[List[float]]]:
    blocks: List[Tuple[List[str], List[List[float]]]] = []
    for marker_index, line in enumerate(lines):
        if marker not in line:
            continue
        elements: List[str] = []
        values: List[List[float]] = []
        started = False
        for candidate in lines[marker_index + 1 :]:
            match = row_pattern.match(candidate)
            if match:
                started = True
                elements.append(match.group(element_group))
                values.append([_number(match.group(index)) for index in value_groups])
            elif started:
                break
        if len(values) == expected_rows:
            blocks.append((elements, values))
    if not blocks:
        raise AbacusParseError(
            "no complete {0}-row block found after marker {1!r}".format(expected_rows, marker)
        )
    return blocks[-1]


def _last_cell(lines: Sequence[str]) -> List[List[float]]:
    candidates: List[List[List[float]]] = []
    row = re.compile(r"^\s*({0})\s+({0})\s+({0})\s*$".format(FLOAT))
    for marker_index, line in enumerate(lines):
        if "Lattice vectors:" not in line:
            continue
        cell: List[List[float]] = []
        for candidate in lines[marker_index + 1 : marker_index + 4]:
            match = row.match(candidate)
            if not match:
                break
            cell.append([_number(match.group(index)) for index in (1, 2, 3)])
        if len(cell) == 3:
            candidates.append(cell)
    if not candidates:
        raise AbacusParseError("no complete lattice-vector block found")
    return candidates[-1]


def parse_abacus_log(
    path: Path, require_converged: bool = True, *, payload: Optional[bytes] = None,
) -> AbacusFrame:
    """Parse the final complete energy, coordinate, cell, and force blocks.

    ABACUS may write final energy and force blocks after exhausting ``scf_nmax``.
    Those values are rejected by default unless the explicit convergence marker is
    also present. Pass a byte snapshot to parse exactly the content hashed by the converter.
    """

    path = Path(path).expanduser().resolve()
    if payload is None:
        if not path.is_file():
            raise AbacusParseError("missing ABACUS log: {0}".format(path))
        payload = path.read_bytes()
    lines = payload.decode("utf-8", errors="replace").splitlines()
    text = "\n".join(lines)
    atom_counts = re.findall(r"TOTAL ATOM NUMBER\s*=\s*(\d+)", text)
    if not atom_counts:
        raise AbacusParseError("TOTAL ATOM NUMBER is missing: {0}".format(path))
    natoms = int(atom_counts[-1])
    if natoms <= 0:
        raise AbacusParseError("atom count must be positive")
    if text.count("!FINAL_ETOT_IS") != 1 or text.count("TOTAL-FORCE (eV/Angstrom)") != 1:
        raise AbacusParseError("expected one single-point result; split multi-step or concatenated logs first")
    units = re.findall(r"CARTESIAN COORDINATES \(\s*UNIT\s*=\s*(" + FLOAT + r")\s+Bohr", text)
    if not units:
        raise AbacusParseError("Cartesian length unit is missing or unsupported")
    scale = _number(units[-1]) * 0.529177210903
    if scale <= 0:
        raise AbacusParseError("length unit must be positive")
    converged = "charge density convergence is achieved" in text
    if require_converged and not converged:
        raise AbacusParseError("SCF did not converge: {0}".format(path))

    energies = re.findall(r"!FINAL_ETOT_IS\s+({0})\s+eV".format(FLOAT), text)
    if not energies:
        raise AbacusParseError("final ABACUS energy is missing: {0}".format(path))

    coordinate_row = re.compile(
        r"^\s*tauc_([A-Za-z]+)\d+\s+({0})\s+({0})\s+({0})(?:\s+.*)?$".format(FLOAT)
    )
    coord_elements, coordinates = _last_complete_block(
        lines,
        "CARTESIAN COORDINATES (",
        coordinate_row,
        natoms,
        (2, 3, 4),
        1,
    )
    force_row = re.compile(
        r"^\s*([A-Za-z]+)\d+\s+({0})\s+({0})\s+({0})\s*$".format(FLOAT)
    )
    force_elements, forces = _last_complete_block(
        lines,
        "TOTAL-FORCE (eV/Angstrom)",
        force_row,
        natoms,
        (2, 3, 4),
        1,
    )
    if coord_elements != force_elements:
        raise AbacusParseError("coordinate and force element orders differ: {0}".format(path))
    return AbacusFrame(
        source=str(path),
        converged=converged,
        energy_ev=_number(energies[-1]),
        cell_angstrom=[[v * scale for v in row] for row in _last_cell(lines)],
        coordinates_angstrom=[[v * scale for v in row] for row in coordinates],
        forces_ev_per_angstrom=forces,
        elements=coord_elements,
    )


def read_atom_order(
    path: Path, natoms: int, *, payload: Optional[bytes] = None,
) -> List[Tuple[int, int, str]]:
    """Read a one-based ``abacus_index -> source_index`` TSV mapping."""

    path = Path(path).expanduser().resolve()
    if payload is None:
        payload = path.read_bytes()
    with io.StringIO(payload.decode("utf-8"), newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    try:
        mapping = [
            (int(row["abacus_index"]), int(row["source_index"]), row["element"])
            for row in rows
        ]
    except (KeyError, TypeError, ValueError) as exc:
        raise AbacusParseError("invalid atom-order TSV {0}: {1}".format(path, exc))
    expected = list(range(1, natoms + 1))
    if len(mapping) != natoms:
        raise AbacusParseError(
            "atom-order row count is {0}, expected {1}: {2}".format(len(mapping), natoms, path)
        )
    if sorted(item[0] for item in mapping) != expected:
        raise AbacusParseError("invalid ABACUS indices: {0}".format(path))
    if sorted(item[1] for item in mapping) != expected:
        raise AbacusParseError("invalid source indices: {0}".format(path))
    return mapping


def restore_source_order(
    frame: AbacusFrame, mapping_path: Optional[Path], *, payload: Optional[bytes] = None,
) -> AbacusFrame:
    """Restore coordinates and forces to a source structure's atom order."""

    if mapping_path is None:
        return frame
    mapping = read_atom_order(mapping_path, frame.natoms, payload=payload)
    coordinates: List[Optional[List[float]]] = [None] * frame.natoms
    forces: List[Optional[List[float]]] = [None] * frame.natoms
    elements: List[Optional[str]] = [None] * frame.natoms
    for abacus_index, source_index, expected_element in mapping:
        actual_element = frame.elements[abacus_index - 1]
        if actual_element != expected_element:
            raise AbacusParseError(
                "element mismatch at ABACUS index {0}: {1} != {2}".format(
                    abacus_index, actual_element, expected_element
                )
            )
        coordinates[source_index - 1] = frame.coordinates_angstrom[abacus_index - 1]
        forces[source_index - 1] = frame.forces_ev_per_angstrom[abacus_index - 1]
        elements[source_index - 1] = actual_element
    if any(value is None for value in coordinates + forces + elements):
        raise AbacusParseError("atom-order restoration left unassigned values")
    return replace(
        frame,
        coordinates_angstrom=[value for value in coordinates if value is not None],
        forces_ev_per_angstrom=[value for value in forces if value is not None],
        elements=[value for value in elements if value is not None],
    )


def find_atom_order(
    log_path: Path, name: str = "atom-order.tsv", *, root: Optional[Path] = None,
) -> Optional[Path]:
    """Find an optional mapping next to the log or up to two parents above it."""

    current = Path(log_path).resolve().parent
    for _ in range(3):
        if root is not None and not current.is_relative_to(root):
            break
        candidate = current / name
        if candidate.is_file():
            return candidate
        current = current.parent
    return None
