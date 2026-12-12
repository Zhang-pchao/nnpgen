"""Synthetic checks for exact frame comparisons and read-only QA."""

import argparse
import json

import numpy as np
import pytest

from nnpgen.dataset import quality
from nnpgen.dataset.provenance import build_index


def _system(root, coords, energy, forces=None, box=None, types=(0, 1)):
    data = root / "set.000"
    data.mkdir(parents=True)
    (root / "type_map.raw").write_text("H O\n")
    (root / "type.raw").write_text(" ".join(map(str, types)) + "\n")
    frames = len(energy)
    coords = np.asarray(coords, dtype=float).reshape(frames, len(types), 3)
    np.save(data / "coord.npy", coords)
    np.save(data / "energy.npy", np.asarray(energy, dtype=float))
    np.save(data / "force.npy", np.zeros_like(coords) if forces is None else np.asarray(forces, dtype=float))
    np.save(data / "box.npy", np.tile(np.eye(3) * 5, (frames, 1, 1)) if box is None else np.asarray(box))


def _index(tmp_path, name, coords, energy, *, sources=None, **kwargs):
    root = tmp_path / name
    _system(root, coords, energy, **kwargs)
    source_path = None
    if sources:
        source_path = tmp_path / f"{name}-sources.tsv"
        source_path.write_text(
            "system\tset\tframe\tsource_id\tsource_frame\tgroup\n"
            + "".join(f".\tset.000\t{i}\t{sid}\t{frame}\t{group}\n"
                      for i, (sid, frame, group) in enumerate(sources))
        )
    path = tmp_path / f"{name}-index.json"
    build_index(root, path, sources=source_path)
    return path


def test_summary_by_composition_and_bounded_examples(tmp_path):
    root = tmp_path / "systems"
    coords = [[0, 0, 0], [1, 0, 0]]
    _system(root / "two", [coords] * 3, [2, 2, 8], forces=[[[0, 0, 0], [3, 4, 0]]] * 3)
    _system(root / "one", [[[0, 0, 0]]], [-1], types=(0,))
    path = tmp_path / "index.json"
    build_index(root, path)
    report = quality.quality_report(path, max_force=4.5, max_examples=1)
    assert report["status"] == "FAIL" and report["policy_failed"]
    assert report["index"]["frames"] == 4
    assert len(report["compositions"]) == 2
    summary = next(s for s in report["compositions"] if s["frames"] == 3)
    assert summary["energy_per_atom_eV"] == {"count": 3, "min": 1, "max": 4, "mean": 2}
    assert summary["force_norm_eV_per_A"] == {"count": 6, "min": 0, "max": 5, "mean": 2.5}
    findings = report["findings"]
    assert findings["duplicate_geometry"]["count"] == 2
    assert findings["conflicting_labels"]["count"] == 1
    witness = findings["conflicting_labels"]["examples"][0]
    assert witness["location"]["frame"] == 2 and witness["reference"]["frame"] == 0
    assert witness["location"]["system"] == "two" and witness["location"]["set"] == "set.000"
    assert findings["high_force"]["count"] == 3 and len(findings["high_force"]["examples"]) == 1
    assert findings["high_force"]["examples"][0]["atom"] == 1
    assert "short_distance" not in findings


def test_triclinic_periodic_minimum_image_and_invalid_cells(tmp_path):
    pytest.importorskip("ase")
    cell = np.array([[2.0, 0, 0], [1.9, 0.3, 0], [0, 0, 3.0]])
    # Rounding each fractional displacement would leave this vector unchanged.
    delta = np.array([0.47, 0.47, 0]) @ cell
    coords = [[0, 0, 0], delta]
    path = _index(tmp_path, "triclinic", [coords] * 3, [0, 0, 0],
                  box=[cell, np.zeros((3, 3)), np.diag([-1.0, 1.0, 1.0])])
    report = quality.quality_report(path, min_distance=0.2)
    assert report["status"] == "FAIL" and report["distance_frames_checked"] == 1
    assert report["findings"]["invalid_cell"]["count"] == 2
    alert = report["findings"]["short_distance"]
    assert alert["count"] == 1
    assert alert["examples"][0]["distance_A"] == pytest.approx(np.linalg.norm(delta - cell[1]))
    assert alert["examples"][0]["atoms"] == [0, 1]


def test_cross_index_match_and_declared_provenance_are_independent(tmp_path):
    a = [[0, 0, 0], [1, 0, 0]]
    b = [[0, 0, 0], [2, 0, 0]]
    c = [[0, 0, 0], [3, 0, 0]]
    d = [[0, 0, 0], [4, 0, 0]]
    left = _index(tmp_path, "left", [a, b, c], [1, 2, 3],
                  sources=[("x", 1, "first"), ("y", 0, "second"), ("z", 0, "shared")])
    right = _index(tmp_path, "right", [a[::-1], a[::-1], d], [1, 5, 6], types=(1, 0),
                   sources=[("new", 0, "other"), ("y", 0, "different"), ("another", 0, "shared")])
    report = quality.quality_report(left, against=right, fail_on="never")
    assert report["status"] == "FAIL" and not report["policy_failed"]
    assert all(entry["status"] == "complete" for entry in report["provenance_coverage"].values())
    findings = report["findings"]
    for name, frame in (("shared_geometry", 0), ("shared_source_frame", 1), ("shared_group", 2)):
        assert findings[name]["count"] == 1
        assert findings[name]["examples"][0]["location"]["frame"] == frame
    conflict = findings["shared_geometry_conflicting_labels"]
    assert conflict["count"] == 1 and conflict["examples"][0]["reference"]["frame"] == 1


def test_missing_provenance_is_unverified(tmp_path):
    left = _index(tmp_path, "left", [[[0, 0, 0], [1, 0, 0]]], [5])
    right = _index(tmp_path, "right", [[[0, 0, 0], [2, 0, 0]]], [6], sources=[("run", 0, "group")])
    report = quality.quality_report(left, against=right, fail_on="warning")
    assert report["status"] == "UNVERIFIED" and report["policy_failed"]
    for check in report["provenance_coverage"].values():
        assert check["status"] == "unverified"
        assert check["missing"]["index"]["count"] == 1 and check["missing"]["against"]["count"] == 0
    assert report["findings"]["shared_geometry"]["count"] == 0


def test_policy_report_written_before_exit_and_no_replacement(tmp_path, capsys):
    coords = [[0, 0, 0], [1, 0, 0]]
    path = _index(tmp_path, "dataset", [coords] * 2, [1, 1])
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    report = quality.quality_report(path)
    assert report["status"] == "WARN" and not report["policy_failed"]
    parser = argparse.ArgumentParser()
    quality.add_arguments(parser)
    output = tmp_path / "qa.json"
    args = parser.parse_args(["--index", str(path), "--fail-on", "warning", "--max-examples", "0",
                              "--max-force", "0", "--output", str(output)])
    capsys.readouterr()
    with pytest.raises(ValueError, match="fail-on"):
        quality.run(args)
    result = json.loads(output.read_text())
    assert result == json.loads(capsys.readouterr().out)
    assert result["findings"]["duplicate_geometry"]["examples"] == []
    assert result["findings"]["high_force"]["count"] == 0
    with pytest.raises(FileExistsError):
        quality.run(args)
    assert all(p.read_bytes() == data for p, data in before.items())
    assert json.loads(output.read_text()) == result


@pytest.mark.parametrize("kwargs", [
    {"max_force": -1}, {"max_force": np.nan}, {"min_distance": np.inf}, {"min_distance": 0},
    {"max_examples": -1}, {"fail_on": "ignore"},
])
def test_reject_bad_policy_before_reading_data(tmp_path, kwargs):
    with pytest.raises(ValueError):
        quality.quality_report(tmp_path / "absent.json", **kwargs)


def test_changed_arrays_are_not_compared_against_stale_identity(tmp_path):
    path = _index(tmp_path, "dataset", [[[0, 0, 0], [1, 0, 0]]], [1])
    assert quality.quality_report(path)["status"] == "PASS"
    np.save(tmp_path / "dataset/set.000/energy.npy", np.array([2.0]))
    with pytest.raises(ValueError):
        quality.quality_report(path, fail_on="never")


def test_report_cannot_pollute_either_dataset(tmp_path):
    left = _index(tmp_path, "left", [[[0, 0, 0], [1, 0, 0]]], [5])
    right = _index(tmp_path, "right", [[[0, 0, 0], [2, 0, 0]]], [6])
    for name in ("left", "right"):
        output = tmp_path / name / "set.000/report.json"
        with pytest.raises(ValueError, match="outside"):
            quality.quality_report(left, against=right, output=output)
        assert not output.exists()
    link = tmp_path / "broken"
    link.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        quality.quality_report(left, output=link)
    assert link.is_symlink() and not (tmp_path / "missing").exists()


def test_cross_index_no_matches_with_declared_distinct_sources(tmp_path):
    left = _index(tmp_path, "left", [[[0, 0, 0], [1, 0, 0]]], [5], sources=[("a", 0, "one")])
    right = _index(tmp_path, "right", [[[0, 0, 0], [6, 0, 0]]], [5], sources=[("b", 0, "two")])
    # Same geometry under a periodic translation of atom 1, different exact coordinates.
    report = quality.quality_report(left, against=right, fail_on="warning")
    assert report["status"] == "PASS" and not report["policy_failed"]
    assert all(f["count"] == 0 for f in report["findings"].values())


def test_minimum_image_threshold_roundoff(tmp_path):
    pytest.importorskip("ase")
    path = _index(tmp_path, "ties", [[[0, 0, 0], [0.9, 0, 0]]], [0], box=[np.eye(3) * 3])
    assert quality.quality_report(path, min_distance=0.9)["status"] == "PASS"
    assert quality.quality_report(path, min_distance=0.900001)["status"] == "WARN"


def test_disjoint_frames_from_same_trajectory_warn(tmp_path):
    left = _index(tmp_path, "left", [[[0, 0, 0], [1, 0, 0]]], [1], sources=[("run", 0, "one")])
    right = _index(tmp_path, "right", [[[0, 0, 0], [2, 0, 0]]], [2], sources=[("run", 1, "two")])
    report = quality.quality_report(left, against=right, fail_on="warning")
    assert report["status"] == "WARN" and report["policy_failed"]
    assert report["findings"]["shared_source"]["count"] == 1
    assert report["findings"]["shared_source_frame"]["count"] == 0
