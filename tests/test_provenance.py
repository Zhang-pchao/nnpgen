"""Portable identities, source coverage and independent change detection."""

import json

import numpy as np
import pytest

from nnpgen.cli import main
from nnpgen.dataset import provenance as prov
from nnpgen.dataset.quality import quality_report


def system(root, permute=False):
    folder = root / "set.000"
    folder.mkdir(parents=True)
    (root / "type_map.raw").write_text("O H\n" if permute else "H O\n")
    (root / "type.raw").write_text("1 0 1\n" if permute else "1 0 0\n")
    order = [2, 0, 1] if permute else [0, 1, 2]
    coords = np.arange(9).reshape(3, 3).astype(">f4" if permute else "<f8")
    coords[0, 0] = -0.0 if permute else 0.0
    np.save(folder / "coord.npy", coords[order].reshape(1, 9))
    np.save(folder / "force.npy", (coords + 1)[order].reshape(1, 9))
    np.save(folder / "box.npy", np.eye(3)[None] * 10)
    np.save(folder / "energy.npy", [-1])
    return root


def test_exact_fingerprints_with_atom_permutation_and_remapped_types(tmp_path):
    a = system(tmp_path / "one")
    b = system(tmp_path / "two", permute=True)
    one = prov.build_index(a, tmp_path / "a.json")
    two = prov.build_index(b, tmp_path / "b.json")
    assert one.dataset_id != two.dataset_id  # Raw bytes differ.
    assert one.rows == two.rows
    np.save(b / "set.000/force.npy", np.load(a / "set.000/force.npy"))
    changed = prov.build_index(b, tmp_path / "c.json")
    assert one.rows[0]["geometry_sha256"] == changed.rows[0]["geometry_sha256"]
    assert one.rows[0]["labels_sha256"] != changed.rows[0]["labels_sha256"]
    report = quality_report(changed.path, against=one.path)
    assert report["findings"]["shared_geometry_conflicting_labels"]["count"] == 1


def test_nested_sources_and_relocation(tmp_path):
    base = tmp_path / "original"
    root = base / "systems"
    for name in ("first", "sub/second"):
        folder = system(root / name)
        (folder / "sources.tsv").write_text(
            "system\tset\tframe\tsource_id\tsource_frame\tgroup\n"
            f".\tset.000\t0\t{name}\t21\tproject\n")
    index = prov.build_index(root, base / "data.json")
    assert str(base) not in index.path.read_text()
    assert [(r["system"], r["source_id"]) for r in index.rows] == [
        ("first", "first"), ("sub/second", "sub/second")]
    moved = base.rename(tmp_path / "moved")
    copy = prov.load_index(moved / "data.json")
    assert copy.dataset_id == index.dataset_id and copy.sha256 == index.sha256
    assert prov.build_index(copy.root, moved / "again.json").dataset_id == copy.dataset_id
    table = copy.root / "sub/second/sources.tsv"
    table.write_text(table.read_text().replace("21", "22"))
    with pytest.raises(ValueError, match="source table"):
        prov.load_index(copy.path)
    table.unlink()
    with pytest.raises(ValueError, match="missing source row"):
        prov.load_index(copy.path)


def test_cli_metadata_lookup_and_export(tmp_path, capsys):
    root = system(tmp_path / "system")
    meta, dest, table = (tmp_path / x for x in ("meta.json", "index.json", "external.tsv"))
    meta.write_text('{"units":{"energy":"eV"}}')
    main(["dataset", "provenance", "--root", str(root), "--output", str(dest), "--metadata", str(meta)])
    expected = json.loads(capsys.readouterr().out)["dataset_id"]
    index = prov.load_index(dest)
    assert index.metadata["units"]["energy"] == "eV"
    args = ["dataset", "verify-provenance", "--index", str(dest)]
    main(args + ["--expect-id", expected, "--frame-id", index.rows[0]["frame_id"], "--export-sources", str(table)])
    result = json.loads(capsys.readouterr().out)
    assert result["frame"] == index.rows[0] and result["sources_exported"] == 1
    new = prov.build_index(root, tmp_path / "new.json", sources=table, metadata=index.metadata)
    assert new.rows == index.rows and new.dataset_id != expected
    for flag, value in (("--expect-id", ""), ("--frame-id", ""), ("--expect-id", "f"*64),
                        ("--frame-id", "x"), ("--export-sources", str(table))):
        with pytest.raises(SystemExit):
            main(args + [flag, value])
    table.write_text(table.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        prov.load_index(new.path)


ROW = ".\tset.000\t0\ttrajectory\t4\n"


@pytest.mark.parametrize("rows, message", [
    ("", "missing source row"), (ROW * 2, "duplicate source row"),
    (ROW + ROW.replace(".\t", "extra\t"), "unknown source row"),
    (ROW.replace("trajectory", ""), "supplied together"),
    (ROW.replace("\t4", "\t-1"), "nonnegative"),
    (ROW.replace("\t4", ""), "column count"),
])
def test_invalid_coverage(tmp_path, rows, message):
    root = system(tmp_path / "dp")
    (root / "sources.tsv").write_text("system\tset\tframe\tsource_id\tsource_frame\n" + rows)
    with pytest.raises(ValueError, match=message):
        prov.build_index(root, tmp_path / "data.json")
    assert not (tmp_path / "data.json").exists()


@pytest.mark.parametrize("issue, match", [
    ("nopbc", "requires periodic"), ("extra", "unsupported NPY"),
    ("large", "float64 range"), ("link", "outside dataset root"),
])
def test_reject_unsupported_inputs(tmp_path, issue, match):
    root = system(tmp_path / "dp")
    energy = root / "set.000/energy.npy"
    if issue == "large":
        np.save(energy, [2**53 + 1])
    elif issue == "link":
        energy.symlink_to(energy.rename(tmp_path / "outside.npy"))
    elif issue == "extra":
        np.save(energy.with_name("unknown.npy"), [1.0])
    else:
        (root / "nopbc").touch()
    with pytest.raises(ValueError, match=match):
        prov.build_index(root, tmp_path / "data.json")


def test_change_during_indexing_or_quality_prevents_publication(tmp_path, monkeypatch):
    root = system(tmp_path / "dp")
    table = root / "sources.tsv"
    table.write_text("system\tset\tframe\tsource_id\tsource_frame\n" + ROW)
    path = tmp_path / "index.json"
    original = prov._fingerprints

    def alter_table(*args):
        table.write_text(table.read_text().replace("trajectory", "other"))
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(prov, "_fingerprints", alter_table)
        with pytest.raises(ValueError, match="changed"):
            prov.build_index(root, path)
    assert not path.exists()
    prov.build_index(root, path)
    original_frames = prov.iter_frames

    def alter_array(index):
        np.save(root / "set.000/energy.npy", [17])
        yield from original_frames(index)

    monkeypatch.setattr(prov, "iter_frames", alter_array)
    with pytest.raises(ValueError, match="changed"):
        quality_report(path, output=tmp_path / "quality.json", fail_on="never")
    assert not (tmp_path / "quality.json").exists()
