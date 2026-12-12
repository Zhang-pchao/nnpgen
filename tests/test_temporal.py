"""Synthetic sparse time series and split-boundary regression checks."""

import json

import numpy as np
import pytest

from nnpgen.cli import main
from nnpgen.dataset import temporal
from nnpgen.dataset.provenance import build_index


def _system(root, energy, peaks, natoms=2):
    data = root / "set.000"
    data.mkdir(parents=True)
    (root / "type.raw").write_text("0\n" * natoms)
    (root / "type_map.raw").write_text("H\n")
    n = len(energy)
    force = np.zeros((n, natoms, 3))
    force[:, -1, 0] = np.asarray(peaks) * 0.6
    force[:, -1, 1] = np.asarray(peaks) * 0.8
    np.save(data / "coord.npy", np.zeros_like(force))
    np.save(data / "energy.npy", np.asarray(energy, dtype=float) * natoms)
    np.save(data / "force.npy", force)
    np.save(data / "box.npy", np.tile(np.eye(3) * 8, (n, 1, 1)))


def _index(tmp_path, name, times, *, source="run", energy=None, peaks=None):
    root = tmp_path / name
    values = list(range(1, len(times) + 1))
    _system(root, values if energy is None else energy, values if peaks is None else peaks)
    if source is not None:
        (root / "sources.tsv").write_text(
            "system\tset\tframe\tsource_id\tsource_frame\n"
            + "".join(f".\tset.000\t{i}\t{source if t is not None else ''}\t{t if t is not None else ''}\n"
                      for i, t in enumerate(times))
        )
    return build_index(root, tmp_path / f"{name}.json").path


def test_sparse_lags_not_file_order_and_separate_observables(tmp_path):
    index = _index(tmp_path, "series", [5, 1, 7, 3, 11], energy=[3, 1, 4, 2, 7], peaks=[1, 1, 4, 4, 3])
    result = temporal.temporal_report(index, lags=[2, 4])
    assert result["status"] == "PASS" and result["cross"] is None
    two, four = result["series"][0]["lags"]
    assert two["pairs"] == four["pairs"] == 3
    assert two["energy_per_atom"] == pytest.approx(1)
    assert two["max_force_norm"] == pytest.approx(-1)
    assert four["energy_per_atom"] == pytest.approx(np.corrcoef([1, 2, 4], [3, 4, 7])[0, 1])
    unsupported = temporal.temporal_report(index)
    assert unsupported["status"] == "UNVERIFIED"
    assert unsupported["series"][0]["lags"][0]["pairs"] == 0


def test_huge_original_frame_numbers_nearest_lag_and_distinct_sources(tmp_path):
    base = 10**30
    left = _index(tmp_path, "left", [base + k for k in (0, 3, 6, 9)])
    right = _index(tmp_path, "right", [base + 100, base + 12])
    separate = _index(tmp_path, "separate", [base], source="unrelated")
    report = temporal.temporal_report(left, against=right, lags=[3], guard_frames=2)
    assert report["status"] == "PASS"
    assert report["cross"]["minimum_lag"] == 3 and not report["cross"]["pairs_within_guard"]
    assert report["cross"]["closest"]["index"]["source_frame"] == base + 9
    assert report["cross"]["closest"]["against"]["source_frame"] == base + 12
    distinct = temporal.temporal_report(left, against=separate, lags=[3], guard_frames=999)
    assert distinct["status"] == "PASS" and distinct["cross"]["minimum_lag"] is None


def test_ambiguous_timestamps_excluded_from_lags_but_count_all_cross_pairs(tmp_path):
    left = _index(tmp_path, "left", [1, 4, 4, 9])
    right = _index(tmp_path, "right", [2, 4, 4, 4, 10, 11])
    within = temporal.temporal_report(left, lags=[3, 8])
    assert within["status"] == "UNVERIFIED"
    assert within["provenance_coverage"]["index"]["ambiguous"]["frames"] == 2
    assert [lag["pairs"] for lag in within["series"][0]["lags"]] == [0, 1]
    exact = temporal.temporal_report(left, against=right)
    assert exact["status"] == "FAIL" and exact["policy_failed"]
    assert exact["cross"]["pairs_within_guard"] == exact["cross"]["exact_pairs"] == 6
    result = temporal.temporal_report(left, against=right, guard_frames=1, max_examples=1, fail_on="never")
    assert result["status"] == "FAIL" and not result["policy_failed"]
    cross = result["cross"]
    assert cross["pairs_within_guard"] == 8 and cross["minimum_lag"] == 0
    assert cross["index_frames_within_guard"] == 4 and cross["against_frames_within_guard"] == 5
    assert len(cross["examples"]) == 1


def test_missing_coverage_constant_endpoints_and_two_pairs(tmp_path):
    partial = _index(tmp_path, "partial", [0, None, 1, 2, 3], peaks=[4] * 5)
    absent = _index(tmp_path, "absent", [0, 1, 2], source=None)
    small = _index(tmp_path, "small", [0, 1, 2])
    result = temporal.temporal_report(partial, against=absent, fail_on="warning", max_examples=0)
    assert result["status"] == result["cross"]["status"] == "UNVERIFIED" and result["policy_failed"]
    assert result["provenance_coverage"]["index"]["missing"] == {"count": 1, "examples": []}
    lag = result["series"][0]["lags"][0]
    assert lag["pairs"] == 3 and lag["max_force_norm"] is None
    assert lag["undefined"] == {"max_force_norm": "constant_endpoint"}
    assert temporal.temporal_report(absent)["series"] == []
    assert temporal.temporal_report(small, fail_on="warning")["status"] == "WARN"


def test_series_never_pooled_across_ids_or_mixed_compositions(tmp_path):
    root = tmp_path / "root"
    table = ["system\tset\tframe\tsource_id\tsource_frame\n"]
    for system, source, atoms, offset in (("a", "x", 1, 0), ("b", "x", 2, 2), ("c", "y", 1, 4)):
        _system(root / system, [1, 2], [4, 5], natoms=atoms)
        for i in range(2):
            table.append(f"{system}\tset.000\t{i}\t{source}\t{offset + i}\n")
    (root / "sources.tsv").write_text("".join(table))
    index = build_index(root, tmp_path / "index.json")
    x, y = temporal.temporal_report(index.path)["series"]
    assert x["lags"][0]["undefined"]["energy_per_atom"] == "mixed_composition"
    assert y["lags"][0]["pairs"] == 1 and y["lags"][0]["energy_per_atom"] is None


def test_cli_writes_before_policy_failure_and_protects_inputs(tmp_path, capsys):
    index = _index(tmp_path, "primary", [0, 1, 2, 3])
    other = _index(tmp_path, "secondary", [4])
    file = tmp_path / "report.json"
    args = ["dataset", "temporal", "--index", str(index), "--against", str(other),
            "--guard-frames", "1", "--lags", "1", "2", "--output", str(file)]
    with pytest.raises(SystemExit, match="fail-on"):
        main(args)
    report = json.loads(file.read_text())
    assert report == json.loads(capsys.readouterr().out) and report["status"] == "FAIL"
    with pytest.raises(FileExistsError):
        temporal.temporal_report(index, output=file)
    with pytest.raises(ValueError, match="outside"):
        temporal.temporal_report(index, against=other, output=tmp_path / "secondary/report.json")
    np.save(tmp_path / "secondary/set.000/energy.npy", np.array([999.0]))
    with pytest.raises(ValueError):
        temporal.temporal_report(index, against=other, fail_on="never")


@pytest.mark.parametrize("options", [{"lags": []}, {"lags": [0]}, {"lags": [1, 1]}, {"lags": [1.5]},
                                     {"guard_frames": 1}, {"guard_frames": -1, "against": "other"},
                                     {"max_examples": -1}, {"fail_on": "unknown"}])
def test_bad_options_fail_before_data_access(options):
    with pytest.raises(ValueError):
        temporal.temporal_report("absent", **options)
