"""Behavioral checks using synthetic fixed-type data and VASP records."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nnpgen.dataset import check_run_systems, dpdata_to_extxyz, validation, vasp_sp2dpdata


def _frame(path, symbol):
    path.mkdir(parents=True)
    (path / "POSCAR").write_text(
        f"frame\n1.0\n3 0 0\n0 3 0\n0 0 3\n{symbol}\n1\nCartesian\n0 0 0\n"
    )
    (path / "OUTCAR").write_text(
        "VOLUME and BASIS-vectors are now\n---\ncutoff\nvolume\nvectors\n"
        "3 0 0\n0 3 0\n0 0 3\nTotal 1 2 3 4 5 6\n"
        "TOTAL-FORCE (eV/Angst)\n---\n0 0 0 -0.5 0.25 0\n---\n"
        "free energy TOTEN = -3.25 eV\n"
    )


def _convert(source, target, *extra):
    parser = argparse.ArgumentParser()
    vasp_sp2dpdata.add_vasp_sp2dpdata_arguments(parser)
    args = parser.parse_args(["--input-root", str(source), "--output-dir", str(target), *extra])
    return vasp_sp2dpdata.run_vasp_sp2dpdata(args)


def test_standalone_converter_infers_global_order_and_validates_after_move(tmp_path):
    source = tmp_path / "input"
    target = tmp_path / "empty"
    target.mkdir()
    _frame(source / "sample_b", "Cu")
    _frame(source / "sample_a", "Zn")
    script = tmp_path / "converter.py"
    shutil.copyfile(vasp_sp2dpdata.__file__, script)
    run = subprocess.run(
        [sys.executable, "-I", str(script), "--input-root", str(source),
         "--output-dir", str(target), "--frame-glob", "sample_*"],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    summary = json.loads(run.stdout)
    assert summary["type_order"] == ["Zn", "Cu"]
    assert summary["frames_converted"] == summary["group_count"] == 2
    for group in summary["groups"]:
        folder = Path(group["output_dir"])
        assert (folder / "type_map.raw").read_text().split() == ["Zn", "Cu"]
        assert (folder / "type.raw").read_text().split() == [str(summary["type_order"].index(group["elements"][0]))]
    relocated = target.rename(tmp_path / "installed")
    assert validation.require_valid_dp_dataset(relocated)["frames"] == 2


def test_conversion_rejects_bad_order_and_never_publishes_partial_dataset(tmp_path):
    source = tmp_path / "input"
    target = tmp_path / "out"
    _frame(source / "system_1/frame_1", "Cu")
    last = source / "system_1/frame_2"
    _frame(last, "Zn")
    for order in ("Zn", "Cu,Zn,Cu", "Cu,,Zn"):
        with pytest.raises(ValueError):
            _convert(source, target, "--type-order", order)
        assert not target.exists()

    (last / "OUTCAR").write_text("incomplete\n")
    with pytest.raises(ValueError, match="frame_2/OUTCAR"):
        _convert(source, target)
    assert list(tmp_path.iterdir()) == [source]
    _convert(source, target, "--max-frames", "1", "--type-order", "Zn,Cu")
    assert validation.require_valid_dp_dataset(target)["frames"] == 1
    assert (target / "type.raw").read_text() == "1\n"
    with pytest.raises(FileExistsError):
        _convert(source, target)
    assert validation.validate_dp_dataset(target)["valid"]


@pytest.mark.parametrize("summary", [{}, [], {"groups": []}, {"groups": [None]},
                                     {"groups": [{"counts": [-1], "elements": ["Cu"]}]}])
def test_validation_rejects_empty_or_invalid_converter_summary(tmp_path, summary):
    (tmp_path / "convert_summary.json").write_text(json.dumps(summary))
    report = validation.validate_dp_dataset(tmp_path)
    assert not report["valid"] and report["errors"]


def test_validation_checks_data_values_type_order_and_report_collision(tmp_path):
    source = tmp_path / "input"
    target = tmp_path / "data"
    _frame(source / "system_1/frame_1", "Zn")
    _convert(source, target, "--type-order", "Zn,Cu")
    with pytest.raises(FileExistsError):
        validation.main(["--dataset-root", str(target), "--output", str(target / "convert_summary.json")])
    validation.require_valid_dp_dataset(target)
    np.save(target / "set.000/force.npy", np.full((1, 3), np.nan))
    (target / "energy.raw").write_text("-3.24\n")
    (target / "type.raw").write_text("1\n")
    report = validation.validate_dp_dataset(target)
    assert not report["valid"]
    for label in ("force.npy", "energy.raw", "type.raw"):
        assert any(label in error for error in report["errors"])


def _xyz_source(tmp_path):
    source = tmp_path / "data"
    folder = source / "set.000"
    folder.mkdir(parents=True)
    (source / "type_map.raw").write_text("Cu Zn\n")
    (source / "type.raw").write_text("1 0\n")
    (source / "nopbc").touch()
    np.save(folder / "coord.npy", np.zeros((2, 2, 3)))
    np.save(folder / "force.npy", np.ones((2, 2, 3)))
    return argparse.Namespace(dataset_dir=source, output_xyz=tmp_path / "out.xyz")


def test_extxyz_no_zero_labels_no_modified_source_and_no_overwrite(tmp_path):
    args = _xyz_source(tmp_path)
    report = dpdata_to_extxyz.run_dpdata_to_extxyz(args)
    assert report["frames_written"] == 2 and report["frames_with_energy"] == 0
    assert not (args.dataset_dir / "dp2xyz_summary.json").exists()
    lines = args.output_xyz.read_text().splitlines()
    assert "energy=" not in lines[1] and 'pbc="F F F"' in lines[1] and "Lattice=" not in lines[1]
    assert lines[2].startswith("Zn ") and lines[3].startswith("Cu ")
    with pytest.raises(FileExistsError):
        dpdata_to_extxyz.run_dpdata_to_extxyz(args)
    assert args.output_xyz.read_text().splitlines() == lines


@pytest.mark.parametrize("bad", ["missing", "nonfinite", "misaligned", "mixed"])
def test_extxyz_bad_later_set_leaves_no_outputs(tmp_path, bad):
    args = _xyz_source(tmp_path)
    folder = args.dataset_dir / "set.001"
    shutil.copytree(args.dataset_dir / "set.000", folder)
    if bad == "missing":
        (folder / "force.npy").unlink()
    elif bad == "nonfinite":
        np.save(folder / "energy.npy", np.array([0.0, np.nan]))
    elif bad == "misaligned":
        np.save(folder / "energy.npy", np.zeros((1, 2)))
    else:
        np.save(folder / "real_atom_types.npy", np.array([[0, 1], [1, 0]]))
    with pytest.raises(ValueError):
        dpdata_to_extxyz.run_dpdata_to_extxyz(args)
    assert list(tmp_path.iterdir()) == [args.dataset_dir]


def test_run_systems_matches_test_token_only_below_scan_root(tmp_path):
    root = tmp_path / "test"
    for name in ("latest", "contest", "test", "set-test-a", "test_data"):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "type_map.raw").write_text("Cu_pv Zn\n")
        (folder / "type.raw").write_text("0 1\n")
    systems, skipped = check_run_systems.scan_dataset_systems(root)
    assert skipped == 3
    assert systems == [str(root / "contest"), str(root / "latest")]
    config = tmp_path / "run.json"
    config.write_text(json.dumps({"model": {"type_map": ["Cu_pv", "Zn"]},
                                  "training_data": {"systems": [systems[0]]}}))
    report = check_run_systems.build_report(argparse.Namespace(run_json=config, dataset_root=systems[0]))
    assert "listed training systems: 1" in report
    assert "listed systems outside dataset root: 0" in report
    assert "invalid type_map.raw order/content among listed systems: 0" in report
    with pytest.raises(FileExistsError):
        check_run_systems.write_report(config, report)


def test_vasp_single_frame_rejects_column_shifts_and_extra_atoms(tmp_path):
    source = tmp_path / "frame"
    target = tmp_path / "data"
    _frame(source, "Zn")
    outcar = source / "OUTCAR"
    full = outcar.read_text()
    for damaged in (full.replace("3 0 0", "NaN 0 0 1 2 3"), full.replace("-0.5", "1 2 3\n1 2 3 -0.5")):
        outcar.write_text(damaged)
        with pytest.raises(ValueError, match="OUTCAR"):
            _convert(source, target, "--frame-glob", ".")
        assert not target.exists()
    outcar.write_text(full)
    _convert(source, target, "--frame-glob", ".")
    validation.require_valid_dp_dataset(target)


def test_extxyz_and_split_reject_incomplete_sibling_group(tmp_path):
    from nnpgen.dataset.split_train_test import main

    source = tmp_path / "data"
    _frame(tmp_path / "input/system_1/frame_1", "Cu")
    _frame(tmp_path / "input/system_1/frame_2", "Cu")
    _convert(tmp_path / "input", source / "_valid")
    incomplete = source / "incomplete"
    incomplete.mkdir()
    (incomplete / "type.raw").write_text("0\n")
    with pytest.raises(ValueError, match="set.*directories"):
        dpdata_to_extxyz.run_dpdata_to_extxyz(argparse.Namespace(dataset_dir=source, output_xyz=tmp_path / "out.xyz"))
    with pytest.raises(ValueError, match="set.*directories"):
        main(["--source-root", str(source), "--train-root", str(tmp_path / "train"),
              "--test-root", str(tmp_path / "test"), "--summary-path", str(tmp_path / "summary.json")])
    assert not (tmp_path / "train").exists()
    assert not (tmp_path / "out.xyz").exists()
