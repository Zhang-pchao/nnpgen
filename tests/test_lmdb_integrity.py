"""Regression checks for LMDB integrity and publication boundaries."""

import hashlib
import json

import numpy as np
import pytest

lmdb = pytest.importorskip("lmdb")
msgpack = pytest.importorskip("msgpack")

from nnpgen.dataset import force_records, lmdb as dataset
from nnpgen.dataset.manifest import build_manifest_rows, write_manifest


@pytest.fixture
def source(tmp_path):
    for index, names in enumerate(("A\nB\n", "B\nA\n")):
        group = tmp_path / str(index)
        group.mkdir()
        (group / "type_map.raw").write_text(names)
        (group / "type.raw").write_text("0 1\n")
        for number in range(2):
            directory = group / f"set.{number:03d}"
            directory.mkdir()
            coords = np.arange(12, dtype=float).reshape(2, 2, 3) + index * 100 + number * 10
            np.save(directory / "coord.npy", coords)
            np.save(directory / "box.npy", np.tile(np.eye(3), (2, 1, 1)))
            np.save(directory / "energy.npy", np.arange(2.0))
            np.save(directory / "force.npy", -coords)
            if number:
                np.save(directory / "virial.npy", np.ones((2, 9)))
    manifest = tmp_path / "systems.tsv"
    rows, _ = build_manifest_rows([tmp_path])
    write_manifest(manifest, rows, relative_paths=True)
    return manifest, tmp_path / "data.lmdb", tmp_path / "conversion.json"


def test_capped_conversion_across_sets_and_systems(source, tmp_path):
    manifest, db, _ = source
    report = dataset.convert_npy_to_lmdb(*source, max_frames_per_system=3)
    assert report["frames"] == report["checked_frames"] == 6
    assert report["virial_frames"] == 2
    assert not dataset.compare_npy_lmdb(manifest, db)["valid"]
    assert not dataset.compare_npy_lmdb(manifest, db, max_frames_per_system=2)["valid"]
    output = tmp_path / "comparison.json"
    dataset.main(["compare", "--manifest", str(manifest), "--lmdb", str(db),
                  "--max-frames-per-system", "3", "--output", str(output)])
    result = json.loads(output.read_text())
    assert result["valid"] and result["frames_compared"] == 6
    assert result["max_abs_difference"]["virials"] == 0.0
    with pytest.raises(FileExistsError):
        dataset.compare_npy_lmdb(manifest, db, output)
    with pytest.raises(FileExistsError):
        dataset.main(["validate", "--input", str(db), "--output", str(output)])
    assert json.loads(output.read_text()) == result
    with pytest.raises(ValueError, match="sample-frames"):
        dataset.validate_lmdb(db, sample_frames=0)
    for tol in (np.nan, np.inf, -1):
        with pytest.raises(ValueError, match="atol"):
            dataset.compare_npy_lmdb(manifest, db, atol=tol)


@pytest.mark.parametrize("field, value", [("type.raw", "1 0\n"), ("type_map.raw", "B\nA\n")])
def test_source_type_drift_is_not_silent(source, tmp_path, field, value):
    (tmp_path / "0" / field).write_text(value)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        dataset.convert_npy_to_lmdb(*source)
    assert not source[1].exists() and not source[2].exists()


def test_unsupported_labels_are_not_dropped(source, tmp_path):
    np.save(tmp_path / "0/set.000/atom_pref.npy", np.ones((2, 2)))
    with pytest.raises(ValueError, match="atom_pref"):
        dataset.convert_npy_to_lmdb(*source)


def test_refuse_colliding_and_existing_destinations(source, tmp_path):
    manifest, db, report = source
    with pytest.raises(ValueError):
        dataset.convert_npy_to_lmdb(manifest, db, db / "inside.json")
    with pytest.raises(FileExistsError):
        dataset.convert_npy_to_lmdb(manifest, db, manifest)
    db.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        dataset.convert_npy_to_lmdb(*source)
    assert db.is_symlink() and not report.exists()


def test_failed_staged_validation_prevents_publication(source, tmp_path, monkeypatch):
    def fail(path, full):
        assert path.parent == tmp_path and full and (path / "data.mdb").exists()
        return {"valid": False, "errors": ["staging defect"]}

    monkeypatch.setattr(dataset, "validate_lmdb", fail)
    with pytest.raises(ValueError, match="staging defect"):
        dataset.convert_npy_to_lmdb(*source)
    assert not source[1].exists() and not source[2].exists()
    assert not list(tmp_path.glob(".*.staging.*"))


def test_too_small_map_leaves_no_staged_files(source, tmp_path):
    with pytest.raises(ValueError, match="map-size-gib"):
        dataset.convert_npy_to_lmdb(*source, map_size=8192)
    assert not source[1].exists() and not source[2].exists()
    assert not list(tmp_path.glob(".*.staging.*"))


def mutate(db, key, edit):
    with lmdb.open(str(db)) as env, env.begin(write=True) as txn:
        old = msgpack.unpackb(txn.get(key), raw=False)
        txn.put(key, msgpack.packb(edit(old), use_bin_type=True))


@pytest.mark.parametrize("edit", [
    lambda m: {},
    lambda m: [],
    lambda m: dict(m, nframes=0),
    lambda m: dict(m, nframes="8"),
    lambda m: dict(m, type_map=[b"A", "B"]),
    lambda m: dict(m, frame_nlocs=[0] * 8),
    lambda m: dict(m, frame_system_ids=[0]),
    lambda m: dict(m, frame_set_ids=[True] * 8),
    lambda m: dict(m, system_info=None),
    lambda m: dict(m, label_policy="unexpected"),
])
def test_malformed_metadata_fails_cleanly(source, edit):
    dataset.convert_npy_to_lmdb(*source)
    manifest, db, _ = source
    mutate(db, b"__metadata__", edit)
    for result in (dataset.validate_lmdb(db), dataset.compare_npy_lmdb(manifest, db)):
        assert not result["valid"] and result["errors"]
        json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("edit", [
    lambda f: dict(f, forces=dict(f["forces"], data=b"")),
    lambda f: dict(f, coords=dict(f["coords"], shape=[2.0, 3])),
    lambda f: dict(f, energies=dataset._pack_array(np.array([np.inf]))),
    lambda f: dict(f, atom_types=dataset._pack_array(np.array([1, 1]))),
    lambda f: dict(f, atom_types=dataset._pack_array(np.array([1.0, 0.0]))),
])
def test_bad_frames_fail_even_at_large_tolerance(source, edit):
    dataset.convert_npy_to_lmdb(*source)
    manifest, db, _ = source
    mutate(db, dataset._frame_key(1), edit)
    assert not dataset.validate_lmdb(db, full=True)["valid"]
    comparison = dataset.compare_npy_lmdb(manifest, db, atol=100, max_errors=1)
    assert not comparison["valid"] and len(comparison["errors"]) == 1
    json.dumps(comparison, allow_nan=False)


def test_atom_indices_are_exact_even_with_float_tolerance(source):
    dataset.convert_npy_to_lmdb(*source)
    manifest, db, _ = source
    mutate(db, dataset._frame_key(0), lambda f: dict(f, atom_types=dataset._pack_array(np.array([1, 0]))))
    assert dataset.validate_lmdb(db, full=True)["valid"]
    assert not dataset.compare_npy_lmdb(manifest, db, atol=10)["valid"]


def test_force_provenance_is_part_of_staging(tmp_path, monkeypatch):
    frame = tmp_path / "frame.npz"
    np.savez(frame, atom_types=[0], cells=np.eye(3), coords=np.zeros((1, 3)),
             forces=np.ones((1, 3)), atom_pref=np.ones((1, 1)))
    record = dict(path=frame.name, sha256=hashlib.sha256(frame.read_bytes()).hexdigest())
    spec = dict(type_map=["X"], natoms=1, records=[record])
    manifest = tmp_path / "force.json"
    manifest.write_text(json.dumps(spec))
    db = tmp_path / "force.lmdb"

    def fail(path, data):
        assert path.parent != db and not db.exists()
        raise OSError("cannot publish provenance")

    with monkeypatch.context() as context:
        context.setattr(dataset, "write_new_json", fail)
        with pytest.raises(OSError, match="provenance"):
            force_records.convert(manifest, db)
    assert not db.exists() and not list(tmp_path.glob(".*.staging.*"))
    assert force_records.convert(manifest, db)["valid"]
    provenance = json.loads((db / "nnpgen-provenance.json").read_text())
    assert provenance == {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                          "contract": spec}


@pytest.mark.parametrize("overrides", [
    {"type_map": "AB"}, {"type_map": [""]}, {"natoms": 1.5}, {"records": [None]},
    {"records": [{"path": "file.npz"}]}, {"records": {}},
])
def test_invalid_force_contract_raises_value_error(tmp_path, overrides):
    spec = dict(type_map=["A"], natoms=1, records=[dict(path="frame.npz", sha256="0" * 64)])
    manifest = tmp_path / "invalid.json"
    manifest.write_text(json.dumps({**spec, **overrides}))
    with pytest.raises(ValueError):
        force_records.convert(manifest, tmp_path / "invalid.lmdb")
    assert not (tmp_path / "invalid.lmdb").exists() and not list(tmp_path.glob(".*.staging.*"))
