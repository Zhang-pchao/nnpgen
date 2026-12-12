"""Ensure converter provenance follows the actual arrays and survives relocation."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nnpgen.dataset import abacus_to_dpdata, provenance, vasp_sp2dpdata


def _sources(output):
    path = output / "sources.tsv"
    assert str(output.parent) not in path.read_text(encoding="utf-8")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        assert reader.fieldnames == ["system", "set", "frame", "source_id", "source_frame", "group", "metadata"]
        rows = list(reader)
    for row in rows:
        row["metadata"] = json.loads(row["metadata"])
        assert row["set"] == "set.000" and row["group"] == ""
        assert not Path(row["system"]).is_absolute()
        for entry in row["metadata"].values():
            assert not Path(entry["path"]).is_absolute() and ".." not in Path(entry["path"]).parts
    return rows


def _ref(root, path):
    return {"path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _vasp(folder, symbol, energy):
    folder.mkdir(parents=True)
    (folder / "POSCAR").write_text(f"sample\n1\n4 0 0\n0 4 0\n0 0 4\n{symbol}\n1\nCartesian\n0 0 0\n")
    (folder / "OUTCAR").write_bytes((
        "VOLUME and BASIS-vectors are now\n---\ncutoff\nvolume\nvectors\n"
        "4 0 0\n0 4 0\n0 0 4\nTotal 1 2 3 4 5 6\n"
        "TOTAL-FORCE (eV/Angst)\n---\n0 0 0 -0.5 0.25 0\n---\n"
        f"free energy TOTEN = {energy} eV\n"
    ).replace("\n", "\r\n").encode())
    (folder / "tag_finished").touch()
    return folder


def _convert(source, output, *args):
    parser = argparse.ArgumentParser()
    vasp_sp2dpdata.add_vasp_sp2dpdata_arguments(parser)
    return vasp_sp2dpdata.run_vasp_sp2dpdata(parser.parse_args([
        "--input-root", str(source), "--output-dir", str(output), *args,
    ]))


def test_vasp_sidecar_tracks_group_sorting_filtered_frames_and_set_offsets(tmp_path):
    root = tmp_path / "raw"
    zinc = _vasp(root / "system_1/frame_2", "Zn", -2)
    skipped = _vasp(root / "system_1/frame_3", "Zn", -3)
    (skipped / "tag_finished").unlink()
    last = _vasp(root / "system_1/frame_10", "Zn", -10)
    iron = _vasp(root / "system_2/frame_1", "Fe", -1)
    _vasp(root / "system_2/frame_2", "Fe", -4)
    output = tmp_path / "dp"
    _convert(root, output, "--require-tag-finished", "--max-frames", "3")
    rows = _sources(output)
    assert [r["frame"] for r in rows] == ["0", "0", "1"]
    assert rows[0]["system"] != rows[1]["system"] == rows[2]["system"]
    for row, folder, energy in zip(rows, (iron, zinc, last), (-1, -2, -10)):
        expected = {"outcar": _ref(root, folder / "OUTCAR"), "poscar": _ref(root, folder / "POSCAR")}
        assert row["metadata"] == expected
        assert row["source_id"] == "vasp:" + expected["outcar"]["sha256"]
        assert row["source_frame"] == "0"
        values = np.load(output / row["system"] / row["set"] / "energy.npy")
        assert values[int(row["frame"])] == energy
    index = provenance.build_index(output, tmp_path / "index.json")
    assert provenance._verify_upstream(index, root) == 6
    (iron / "POSCAR").write_text("modified")
    with pytest.raises(ValueError, match="checksum mismatch"):
        provenance._verify_upstream(index, root)


def test_standalone_vasp_links_resolve_to_durable_source_root(tmp_path):
    original = tmp_path / "original"
    task = _vasp(original / "group one/task", "Fe", -1)
    selected = tmp_path / "temporary"
    selected.mkdir()
    (selected / "frame_1").symlink_to(task, target_is_directory=True)
    output = tmp_path / "dp"
    with pytest.raises(ValueError, match="source-root"):
        _convert(selected, output, "--frame-glob", "frame_*")
    assert not output.exists()
    script = tmp_path / "convert.py"
    shutil.copyfile(vasp_sp2dpdata.__file__, script)
    subprocess.run([sys.executable, "-I", str(script), "--input-root", str(selected),
                    "--source-root", str(original), "--frame-glob", "frame_*",
                    "--output-dir", str(output)], check=True, text=True, capture_output=True)
    shutil.rmtree(selected)
    row, = _sources(output)
    assert row["system"] == "." and row["frame"] == "0"
    assert row["metadata"]["outcar"]["path"] == "group one/task/OUTCAR"
    moved = original.rename(tmp_path / "moved")
    index = provenance.build_index(output, tmp_path / "index.json")
    assert provenance._verify_upstream(index, moved) == 2


def _log(path, energy, converged=True):
    path.parent.mkdir(parents=True)
    marker = "charge density convergence is achieved" if converged else "not converged"
    path.write_bytes(f"""TOTAL ATOM NUMBER = 2
CARTESIAN COORDINATES ( UNIT = 1.88973 Bohr ).
 tauc_Fe1 0 0 0
 tauc_O1 1 1 1
Lattice vectors: (Cartesian coordinate: in unit of a_0)
 10 0 0
 0 10 0
 0 0 10
{marker}
 TOTAL-FORCE (eV/Angstrom)
 Fe1 0.01 0.02 0.03
 O1 -0.01 -0.02 -0.03
 !FINAL_ETOT_IS {energy} eV
""".replace("\n", "\r\n").encode())
    return path


def test_abacus_filtered_logs_and_shared_order_mapping(tmp_path):
    root = tmp_path / "raw"
    last = _log(root / "c/run.log", -3)
    _log(root / "b/run.log", -2, False)
    first = _log(root / "a/run.log", -1)
    mapping = root / "order.tsv"
    mapping.write_bytes(b"abacus_index\tsource_index\telement\r\n1\t2\tFe\r\n2\t1\tO\r\n")
    output = tmp_path / "dp"
    abacus_to_dpdata.convert_abacus_logs(root, output, log_glob="*/run.log", atom_order_name="order.tsv")
    rows = _sources(output)
    assert [r["frame"] for r in rows] == ["0", "1"]
    for row, log in zip(rows, (first, last)):
        assert (row["system"], row["source_frame"]) == (".", "0")
        assert row["metadata"] == {"log": _ref(root, log), "atom_order": _ref(root, mapping)}
        assert row["source_id"] == "abacus:" + row["metadata"]["log"]["sha256"]
    assert np.load(output / "set.000/energy.npy").tolist() == [-1, -3]
    assert np.load(output / "set.000/force.npy")[0, 0] == pytest.approx(-0.01)
    assert "b/run.log" in (output / "source_frames.tsv").read_text()
    index = provenance.build_index(output, tmp_path / "index.json")
    assert provenance._verify_upstream(index, root) == 3
    mapping.write_text("changed mapping")
    with pytest.raises(ValueError, match="checksum mismatch"):
        provenance._verify_upstream(index, root)


def test_abacus_mapping_search_stays_below_input_root(tmp_path):
    root = tmp_path / "raw"
    log = _log(root / "running_scf.log", -1)
    (tmp_path / "atom-order.tsv").write_text("outside input root")
    output = tmp_path / "dp"
    with pytest.raises(ValueError, match="without a directory"):
        abacus_to_dpdata.convert_abacus_logs(root, output, atom_order_name="../atom-order.tsv")
    abacus_to_dpdata.convert_abacus_logs(root, output)
    row, = _sources(output)
    assert row["metadata"] == {"log": _ref(root, log)}
    index = provenance.build_index(output, tmp_path / "index.json")
    assert provenance._verify_upstream(index, root) == 1


def test_abacus_hash_covers_exact_parsed_bytes_during_input_change(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    log = _log(root / "running_scf.log", -1)
    original = _ref(root, log)
    parse = abacus_to_dpdata.parse_abacus_log

    def replace_then_parse(path, **kwargs):
        # The source may be updated between reading, parsing and publishing.
        path.write_bytes(path.read_bytes().replace(b"-1 eV", b"-2 eV"))
        return parse(path, **kwargs)

    monkeypatch.setattr(abacus_to_dpdata, "parse_abacus_log", replace_then_parse)
    output = tmp_path / "dp"
    abacus_to_dpdata.convert_abacus_logs(root, output)
    row, = _sources(output)
    assert row["metadata"]["log"] == original
    assert np.load(output / "set.000/energy.npy").tolist() == [-1]
    index = provenance.build_index(output, tmp_path / "index.json")
    with pytest.raises(ValueError, match="checksum mismatch"):
        provenance._verify_upstream(index, root)


def test_last_ionic_result_must_own_its_energy_and_stress(tmp_path):
    root = tmp_path / "raw"
    path = _vasp(root / "system_1/frame_1", "Fe", -1) / "OUTCAR"
    first = path.read_text()
    final = first.replace("TOTEN = -1", "TOTEN = -2")
    for incomplete in (final.split("free energy")[0], final.replace("Total 1 2 3 4 5 6", "")):
        path.write_text(first + incomplete)
        with pytest.raises(ValueError, match="TOTEN|virial"):
            _convert(root, tmp_path / "rejected")
        assert not (tmp_path / "rejected").exists()
    path.write_text(first + final)
    dest = tmp_path / "converted"
    _convert(root, dest)
    assert _sources(dest)[0]["source_frame"] == "1"
    assert np.load(dest / "set.000/energy.npy").item() == -2
