import json

import numpy as np
import pytest

from nnpgen.dataset.abacus import AbacusParseError, parse_abacus_log, restore_source_order
from nnpgen.dataset.abacus_to_dpdata import convert_abacus_logs


def _abacus_log(converged=True, energy=-10.5):
    convergence = " charge density convergence is achieved\n" if converged else " !! convergence has not been achieved @_@\n"
    return f"""
 atom label for species 1 = H
 atom label for species 2 = O
 TOTAL ATOM NUMBER = 2

 CARTESIAN COORDINATES ( UNIT = 1.88973 Bohr ).
 atom x y z mag vx vy vz
 tauc_H1 0.1 0.2 0.3 0 0 0 0
 tauc_O1 1.1 1.2 1.3 0 0 0 0

 Lattice vectors: (Cartesian coordinate: in unit of a_0)
 10.0 0.0 0.0
 0.0 10.0 0.0
 0.0 0.0 10.0
{convergence}
 TOTAL-FORCE (eV/Angstrom)

 atom x y z
 H1 0.01 0.02 0.03
 O1 -0.01 -0.02 -0.03

 !FINAL_ETOT_IS {energy} eV
"""


def test_parse_abacus_requires_explicit_scf_convergence(tmp_path):
    good = tmp_path / "good.log"
    bad = tmp_path / "bad.log"
    good.write_text(_abacus_log(converged=True))
    bad.write_text(_abacus_log(converged=False))

    frame = parse_abacus_log(good)
    assert frame.converged is True
    assert frame.energy_ev == pytest.approx(-10.5)
    assert frame.elements == ["H", "O"]
    assert frame.coordinates_angstrom[1] == pytest.approx(np.array([1.1, 1.2, 1.3]) * 1.88973 * 0.529177210903)
    assert frame.forces_ev_per_angstrom[0] == [0.01, 0.02, 0.03]
    with pytest.raises(AbacusParseError, match="SCF did not converge"):
        parse_abacus_log(bad)
    assert parse_abacus_log(bad, require_converged=False).converged is False


def test_restore_source_order_uses_explicit_mapping(tmp_path):
    log = tmp_path / "running_scf.log"
    log.write_text(_abacus_log())
    mapping = tmp_path / "atom-order.tsv"
    mapping.write_text("abacus_index\tsource_index\telement\n1\t2\tH\n2\t1\tO\n")
    restored = restore_source_order(parse_abacus_log(log), mapping)
    assert restored.elements == ["O", "H"]
    assert restored.coordinates_angstrom[0] == pytest.approx(np.array([1.1, 1.2, 1.3]) * 1.88973 * 0.529177210903)
    assert restored.forces_ev_per_angstrom[1] == [0.01, 0.02, 0.03]


def test_converter_filters_unconverged_frames_and_records_manifest(tmp_path):
    source = tmp_path / "source"
    (source / "frame_a").mkdir(parents=True)
    (source / "frame_b").mkdir(parents=True)
    (source / "frame_a" / "running_scf.log").write_text(_abacus_log(True, -10.5))
    (source / "frame_b" / "running_scf.log").write_text(_abacus_log(False, -10.4))
    output = tmp_path / "dataset"

    summary = convert_abacus_logs(source, output, atom_order_name=None)

    assert summary["logs_found"] == 2
    assert summary["frames_selected"] == 1
    assert summary["frames_skipped"] == 1
    assert np.load(output / "set.000" / "energy.npy").tolist() == [-10.5]
    assert np.load(output / "set.000" / "coord.npy").shape == (1, 6)
    assert np.load(output / "set.000" / "force.npy").shape == (1, 6)
    assert (output / "type_map.raw").read_text().split() == ["H", "O"]
    assert "scf_not_converged" in (output / "source_frames.tsv").read_text()
    report = json.loads((output / "abacus_conversion_summary.json").read_text())
    assert report["schema"] == "nnpgen.abacus-npy.v1"


def test_converter_can_fail_closed_on_any_unconverged_frame(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "running_scf.log").write_text(_abacus_log(False))
    with pytest.raises(ValueError, match="were rejected"):
        convert_abacus_logs(source, tmp_path / "dataset", require_all_converged=True)


def test_abacus_length_scale_and_concatenated_logs(tmp_path):
    path = tmp_path / 'running_scf.log'
    path.write_text(_abacus_log().replace('UNIT = 1.88973 Bohr', 'UNIT = 4 Bohr'))
    frame = parse_abacus_log(path)
    assert frame.cell_angstrom[0][0] == pytest.approx(40 * 0.529177210903)
    assert frame.coordinates_angstrom[0][0] == pytest.approx(0.4 * 0.529177210903)
    path.write_text(_abacus_log() + _abacus_log(False))
    with pytest.raises(AbacusParseError, match='single-point'):
        parse_abacus_log(path)
