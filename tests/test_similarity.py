"""Periodic structure screens, selection and opt-in split constraints."""

import json

import numpy as np
import pytest

from nnpgen.cli import main
from nnpgen.dataset.partition import partition
from nnpgen.dataset.provenance import build_index
from nnpgen.dataset.similarity import _nearest, similarity_report
from nnpgen.dataset.verify_partition import verify_partition


def _index(path, frames, types="0 1", names="A B", cell=None, times=None):
    root = path / "dp"
    folder = root / "set.000"
    folder.mkdir(parents=True)
    (root / "type_map.raw").write_text(names)
    (root / "type.raw").write_text(types)
    coords = np.asarray(frames, dtype=float)
    np.save(folder / "coord.npy", coords)
    np.save(folder / "force.npy", np.zeros_like(coords))
    np.save(folder / "energy.npy", np.arange(len(coords), dtype=float))
    np.save(folder / "box.npy", np.tile(np.eye(3) * 8 if cell is None else cell, (len(coords), 1, 1)))
    if times is not None:
        (root / "sources.tsv").write_text(
            "system\tset\tframe\tsource_id\tsource_frame\n"
            + "".join(f".\tset.000\t{i}\trun\t{t}\n" for i, t in enumerate(times)))
    return build_index(root, path / "index.json")


def _bond(*values):
    return [[[0, 0, 0], [value, 0, 0]] for value in values]


@pytest.mark.parametrize("descriptor", ["local", "pair"])
def test_cross_ignores_order_translation_wrapping_and_labels(tmp_path, descriptor):
    a = _index(tmp_path / "a", _bond(1.25, 1.5))
    b = _index(tmp_path / "b", [[[8.25, 2, 1], [7, 2, 1]]], names="B A")
    out = tmp_path / "quality.json"
    report = similarity_report(a.path, against=b.path, threshold=0, descriptor=descriptor, select=3,
                               all_neighbors=True, fail_on="warning", output=out)
    assert json.loads(out.read_text()) == report
    assert report["status"] == "WARN" and report["policy_failed"]
    assert report["fraction_within_threshold"] == .5
    comp = report["compositions"][0]
    first, second = comp["nearest"]
    assert not first["exact_geometry"] and first["distance_A"] == 0
    expected = .25 * np.sqrt(2 / 6 if descriptor == "local" else 1 / 5)
    assert second["distance_A"] == pytest.approx(expected)
    assert [r["location"]["frame"] for r in comp["sampling"]["selected"]] == [1]
    assert comp["sampling"]["remaining_max_distance_A"] == 0
    with pytest.raises(FileExistsError):
        similarity_report(a.path, output=out)


@pytest.mark.parametrize("descriptor", ["local", "pair"])
def test_skew_cell_permutation_and_coincident_ties(tmp_path, descriptor):
    cell = [[3, 0, 0], [1.2, 2, 0], [.5, .3, 3]]
    frame = [[0, 0, 0], [1, 1, .75]]
    index = _index(tmp_path, [frame, frame[::-1], frame], types="0 0", cell=cell)
    report = similarity_report(index.path, descriptor=descriptor, threshold=0, all_neighbors=True, select=2)
    comp = report["compositions"][0]
    assert comp["within_threshold"] == 3
    assert len(comp["sampling"]["selected"]) == 1
    for r in comp["nearest"]:
        assert r["location"]["frame_id"] != r["reference"]["frame_id"]
        assert r["exact_geometry"] and r["distance_A"] == 0


def test_query_and_farthest_point_selection(tmp_path):
    rng = np.random.default_rng(31)
    values = rng.random((40, 5))
    distances, ids = _nearest(values, None)
    brute = np.linalg.norm(values[:, None] - values[None], axis=-1)
    np.fill_diagonal(brute, np.inf)
    np.testing.assert_allclose(distances, brute.min(axis=1))
    np.testing.assert_array_equal(ids, brute.argmin(axis=1))
    index = _index(tmp_path, _bond(.5, 1, 1.5, 3.5))
    result = similarity_report(index.path, select=2)
    assert result["status"] == "DESCRIPTIVE" and result["within_threshold"] is None
    comp = result["compositions"][0]
    assert [e["location"]["frame"] for e in comp["sampling"]["selected"]] == [2, 3]
    assert comp["sampling"]["remaining_max_distance_A"] == pytest.approx(np.sqrt(1 / 3))


def test_missing_peers_and_invalid_parameters(tmp_path):
    a = _index(tmp_path / "one", _bond(1))
    b = _index(tmp_path / "other", _bond(1), types="0 0")
    for against in (None, b.path):
        result = similarity_report(a.path, against=against, threshold=.1, select=1)
        assert result["status"] == "UNVERIFIED" and result["compared"] == 0
        assert result["fraction_within_threshold"] is None
    for args in ({"threshold": np.nan}, {"descriptor": "pair", "bins": 2}, {"neighbors": 0},
                 {"bins": -1}, {"select": 0}, {"output": b.root / "unsafe.json", "against": b.path}):
        with pytest.raises(ValueError):
            similarity_report(a.path, **args)
    bad = _index(tmp_path / "bad", _bond(1), cell=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="cell"):
        similarity_report(bad.path)


def test_transitive_links_and_guard_reverification(tmp_path):
    index = _index(tmp_path, _bond(1, 1.125, 1.25, 2, 3.5), times=[0, 10, 20, 22, 50])
    out = tmp_path / "partition"
    options = dict(strategy="random", guard_frames=2, similarity_threshold=.08, neighbors=2, bins=3)
    preview = partition(index.path, out, dry_run=True, **options)
    assert preview["components"] == 2
    final = partition(index.path, out, expect_mapping=preview["mapping_sha256"], **options)
    assert final == verify_partition(index.path, out)
    assert final["frames_test"] == 1
    assert json.loads((out / "mapping.jsonl").read_text().splitlines()[-1])["frame"] == 4
    report = out / "report.json"
    final["screening"]["unknown"] = True
    report.write_text(json.dumps(final))
    with pytest.raises(ValueError):
        verify_partition(index.path, out)
    with pytest.raises(ValueError, match="independent"):
        partition(index.path, tmp_path / "next", strategy="random", guard_frames=28)
    with pytest.raises(ValueError, match="independent"):
        partition(index.path, tmp_path / "next", strategy="random", similarity_threshold=1)


def test_inclusive_radius_at_reported_boundary_and_no_silent_fallback(tmp_path):
    idx = _index(tmp_path, _bond(.5, .55, 2, 2))
    peer = similarity_report(idx.path, descriptor="pair")["compositions"][0]["nearest_distance_A"]["max"]
    out = tmp_path / "plan"
    opts = dict(strategy="random", dry_run=True)
    result = partition(idx.path, out, descriptor="pair", similarity_threshold=peer, **opts)
    assert result["components"] == 2
    for args in (dict(guard_frames=1), dict(similarity_threshold=-1), dict(similarity_threshold=np.inf),
                 dict(neighbors=2), dict(descriptor="pair")):
        with pytest.raises(ValueError):
            partition(idx.path, out, **opts, **args)
    assert not out.exists()


def test_cli_report_survives_failed_policy(tmp_path, capsys):
    idx = _index(tmp_path, _bond(1, 7))
    report = tmp_path / "screen.json"
    with pytest.raises(SystemExit, match="policy"):
        main(["dataset", "similarity", "--index", str(idx.path), "--output", str(report),
              "--threshold", "0", "--fail-on", "warning", "--max-examples", "0"])
    result = json.loads(capsys.readouterr().out)
    assert json.loads(report.read_text()) == result
    assert result["within_threshold"] == 2 and result["compositions"][0]["closest"] == []
