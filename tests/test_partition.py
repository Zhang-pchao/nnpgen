"""Synthetic end-to-end checks for linked, portable frame partitions."""

import argparse
import csv
import hashlib
import json

import numpy as np
import pytest

from nnpgen.dataset import partition as module
from nnpgen.dataset.provenance import build_index, load_index


def _dataset(work, systems, annotations=None):
    """Use the same geometry for equal integers, even across systems/sets."""
    root = work / "dataset"
    table = []
    for system, sets in systems.items():
        parent = root / system
        parent.mkdir(parents=True, exist_ok=True)
        (parent / "type.raw").write_text("0 1\n")
        (parent / "type_map.raw").write_text("H O\n")
        for number, geometries in enumerate(sets):
            folder = parent / f"set.{number:03d}"
            folder.mkdir()
            n = len(geometries)
            positions = np.zeros((n, 2, 3), dtype="f4")
            positions[:, 1, 0] = 1 + np.array(geometries) * 0.125
            if number % 2:
                positions = positions.reshape(n, 6)
            np.save(folder / "coord.npy", positions)
            np.save(folder / "force.npy", -positions)
            np.save(folder / "energy.npy", np.arange(len(table), len(table) + n, dtype="f8").reshape(n, 1))
            np.save(folder / "box.npy", np.tile(np.eye(3) * 10, (n, 1, 1)))
            np.save(folder / "virial.npy", np.zeros((n, 9), dtype="f4"))
            for i in range(n):
                table.append([system, folder.name, i])
    if annotations is not None:
        assert len(annotations) == len(table)
        with (root / "sources.tsv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["system", "set", "frame", "source_id", "source_frame", "group", "metadata"])
            for idx, (key, info) in enumerate(zip(table, annotations)):
                writer.writerow([*key, *info, json.dumps({"record": idx})])
    return build_index(root, work / "frames.json", metadata={"units": {"length": "angstrom"}})


def _mapping(root):
    return [json.loads(line) for line in (root / "mapping.jsonl").read_text().splitlines()]


def _check_output(source, root, report):
    assert report["schema"] == "nnpgen.partition.v1" and report["verified"]
    assert report == json.loads((root / "report.json").read_text())
    assert report["index_sha256"] == source.sha256 and report["dataset_id"] == source.dataset_id
    assert report["mapping_sha256"] == hashlib.sha256((root / "mapping.jsonl").read_bytes()).hexdigest()
    mapping = _mapping(root)
    assert len(mapping) == len(source.rows)
    assert {r["frame_id"] for r in mapping} == {r["frame_id"] for r in source.rows}
    for side in ("train", "test"):
        index = load_index(root / f"{side}-index.json")
        assert len(index.rows) == report[f"frames_{side}"] > 0
        assert index.metadata == source.metadata
        assert index.sha256 == report["splits"][side]["index_sha256"]
        assert index.dataset_id == report["splits"][side]["dataset_id"]
        assert index.sources == root / side / "sources.tsv"
        rows = {(r["system"], r["set"], r["frame"]): r for r in index.rows}
        for entry in (r for r in mapping if r["split"] == side):
            assert entry["dataset_id"] == source.dataset_id
            key = entry["output_system"], entry["output_set"], entry["output_frame"]
            output = rows.pop(key)
            assert output["parent_frame_id"] == entry["frame_id"]
            for field in ("geometry_sha256", "labels_sha256", "source_id", "source_frame", "group", "metadata"):
                assert output[field] == entry[field]
            original = source.root / entry["system"] / entry["set"]
            dest = index.root / key[0] / key[1]
            for file in original.glob("*.npy"):
                before, after = np.load(file), np.load(dest / file.name)
                assert after.dtype == before.dtype and after.shape[1:] == before.shape[1:]
                np.testing.assert_array_equal(after[key[2]], before[entry["frame"]])
        assert not rows


def test_system_default_dry_run_and_relocatable_outputs(tmp_path, capsys):
    index = _dataset(tmp_path, {"nested/a": [[0, 1], [2]], "b": [[3]], "c": [[4, 5]]})
    out = tmp_path / "results/split"
    parser = argparse.ArgumentParser()
    module.add_arguments(parser)
    args = ["--index", str(index.path), "--output", str(out), "--test-ratio", "0.33"]
    module.run(parser.parse_args(args + ["--dry-run"]))
    preview = json.loads(capsys.readouterr().out)
    assert not out.parent.exists()
    assert preview["strategy"] == "system" and preview["frames_test"] == 2
    assert preview["dry_run"] and not preview["verified"]
    assert preview["frames_without_source"] == preview["frames_without_group"] == 6
    report = module.run(parser.parse_args(args))
    assert report == json.loads(capsys.readouterr().out)
    assert report["mapping_sha256"] == preview["mapping_sha256"]
    assert {r["system"] for r in _mapping(out) if r["split"] == "test"} == {"c"}
    assert report["achieved_test_ratio"] == 2 / 6
    _check_output(index, out.rename(tmp_path / "moved"), report)


@pytest.mark.parametrize("strategy", module.STRATEGIES)
def test_geometry_and_source_links_are_transitive_in_every_strategy(tmp_path, strategy):
    systems = {"one": [[1]], "two": [[1]], "three": [[2]], "four": [[3]]}
    annotations = [("a", 0, "A"), ("a", 2, "B"), ("a", 2, "C"), ("b", 4, "D")]
    index = _dataset(tmp_path, systems, annotations)
    out = tmp_path / "split"
    options = dict(strategy=strategy, block_size=2 if strategy == "block" else None)
    report = module.partition(index.path, out, **options)
    assert report["components"] == 2
    assert report["duplicate_geometry_frames"] == report["duplicate_source_frames"] == 1
    assert {row["system"] for row in _mapping(out) if row["split"] == "test"} == {"four"}
    _check_output(index, out, report)


def test_group_and_block_constraints_use_annotations_across_single_frame_sets(tmp_path):
    index = _dataset(tmp_path, {".": [[0], [1, 2], [3], [4, 5]]}, [
        ("run", 1, "left"), ("run", 0, "right"), ("other", 0, "left"),
        ("other", 1, "right"), ("run", 2, "left"), ("run", 3, "right"),
    ])
    for strategy in ("group", "block"):
        out = tmp_path / strategy
        report = module.partition(index.path, out, strategy=strategy, test_ratio=0.4,
                                  block_size=2 if strategy == "block" else None)
        held_out = [row for row in _mapping(out) if row["split"] == "test"]
        if strategy == "group":
            assert len(held_out) == 3 and len({r["group"] for r in held_out}) == 1
            assert report["groups_in_both_splits"] == 0
        else:
            assert len(held_out) == 2
            assert len({(r["source_id"], r["source_frame"] // 2) for r in held_out}) == 1
            assert report["group_policy"] == "reported_only" and report["groups_in_both_splits"] == 2
        _check_output(index, out, report)


def test_seeded_random_is_stable_across_moves_and_compacts_frame_numbers(tmp_path):
    start = tmp_path / "start"
    original = _dataset(start, {".": [list(range(10)), [10]]})
    first = module.partition(original.path, tmp_path / "first", strategy="random", seed=17, test_ratio=0.8)
    assert first["frames_test"] == 9
    relocated = start.rename(tmp_path / "away")
    moved = load_index(relocated / "frames.json")
    second = module.partition(moved.path, tmp_path / "second", strategy="random", seed=17, test_ratio=0.8)
    assert first == second
    _check_output(moved, tmp_path / "second", second)
    other = module.partition(moved.path, tmp_path / "other", strategy="random", seed=18, test_ratio=0.8,
                             dry_run=True)
    assert other["mapping_sha256"] != first["mapping_sha256"]


def test_no_fallback_or_writes_for_invalid_or_indivisible_inputs(tmp_path):
    source = _dataset(tmp_path / "single", {".": [[1, 2]]})
    out = tmp_path / "split"
    for options, error in (
        ({}, "independent components"),
        ({"strategy": "group"}, "group metadata"),
        ({"strategy": "source"}, "source_id"),
        ({"strategy": "block"}, "positive --block-size"),
        ({"strategy": "block", "block_size": 0}, "positive --block-size"),
        ({"strategy": "block", "block_size": 2}, "source_id"),
        ({"block_size": 2}, "only applies"),
        ({"test_ratio": float("nan")}, "test-ratio"),
        ({"seed": "text"}, "seed"),
        ({"strategy": "other"}, "Unknown partition strategy"),
    ):
        with pytest.raises(ValueError, match=error):
            module.partition(source.path, out, **options)
    same = _dataset(tmp_path / "linked", {"x": [[1]], "y": [[1]]})
    with pytest.raises(ValueError, match="independent components"):
        module.partition(same.path, out, strategy="random")
    assert not out.exists()


def test_no_source_overlap_no_output_replacement_and_no_stale_reads(tmp_path):
    index = _dataset(tmp_path, {"a": [[1]], "b": [[2]]})
    out = tmp_path / "split"
    with pytest.raises(ValueError, match="overlap"):
        module.partition(index.path, index.root / "output")
    with pytest.raises(ValueError, match="overlap"):
        module.partition(index.path, index.path / "nested")
    link = tmp_path / "link"
    link.symlink_to(out)
    with pytest.raises(FileExistsError):
        module.partition(index.path, link)
    out.mkdir()
    with pytest.raises(FileExistsError):
        module.partition(index.path, out)
    np.save(index.root / "a/set.000/energy.npy", np.array([[4.0]]))
    with pytest.raises(ValueError):
        module.partition(index.path, tmp_path / "stale")
    assert not (tmp_path / "stale").exists()


@pytest.mark.parametrize("damage", ["input", "staged"])
def test_midflight_changes_leave_no_partial_result(tmp_path, monkeypatch, damage):
    index = _dataset(tmp_path, {"a": [[1]], "b": [[2]]})
    copy = module._copy_set

    def corrupt(source, dest, rows):
        copy(source, dest, rows)
        folder = source if damage == "input" else dest
        np.save(folder / "energy.npy", np.array([[99.0]]))

    monkeypatch.setattr(module, "_copy_set", corrupt)
    out = tmp_path / "split"
    with pytest.raises(ValueError, match="changed|readback mismatch"):
        module.partition(index.path, out)
    assert not out.exists() and not list(tmp_path.glob(".nnpgen-partition-*"))


def test_nearest_whole_component_count_is_not_a_greedy_prefix():
    sizes = {"a": 6, "b": 4, "c": 3, "d": 9}
    for seed in range(12):
        assert module._test_components(sizes, seed, 7 / 22) == {"b", "c"}
        assert module._test_components(sizes, seed, 15 / 22) == {"a", "d"}
        assert module._test_components(sizes, seed, 0.01) == {"c"}
        assert module._test_components(sizes, seed, 0.99) == {"a", "b", "d"}


def test_hold_out_entire_source_across_systems(tmp_path):
    index = _dataset(tmp_path, {"x": [[1, 2]], "y": [[3, 4]]}, [
        ("a", 0, "one"), ("b", 0, "two"), ("a", 2, "three"), ("b", 1, "four"),
    ])
    out = tmp_path / "result"
    report = module.partition(index.path, out, strategy="source")
    assert report["frames_test"] == 2
    assert report["source_ids_in_both_splits"] == report["frames_without_source"] == 0
    assert len({r["source_id"] for r in _mapping(out) if r["split"] == "test"}) == 1
    preview = module.partition(index.path, tmp_path / "block", strategy="block", block_size=1, dry_run=True)
    assert preview["source_ids_in_both_splits"] == 1
