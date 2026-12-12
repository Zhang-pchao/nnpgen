"""Preview binding and independent verification of portable partitions."""

import hashlib
import json

import numpy as np
import pytest

from nnpgen.cli import main
from nnpgen.dataset.partition import partition
from nnpgen.dataset.provenance import build_index
from nnpgen.dataset.verify_partition import verify_partition


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    folder = root / "set.000"
    folder.mkdir(parents=True)
    (root / "type.raw").write_text("0\n")
    (root / "type_map.raw").write_text("H\n")
    np.save(folder / "box.npy", np.tile(np.eye(3) * 20, (4, 1, 1)))
    np.save(folder / "coord.npy", np.arange(12.0).reshape(4, 3))
    np.save(folder / "force.npy", np.zeros((4, 3)))
    np.save(folder / "energy.npy", np.arange(4.0))
    return build_index(root, tmp_path / "parent.json")


def test_cli_binds_preview_before_writing_and_verifies_after_relocation(source, tmp_path, capsys):
    out = tmp_path / "new/split"
    args = ["dataset", "partition", "--index", str(source.path), "--output", str(out), "--strategy", "random"]
    main(args + ["--dry-run"])
    digest = json.loads(capsys.readouterr().out)["mapping_sha256"]
    with pytest.raises(SystemExit, match="expect-mapping"):
        main(args + ["--test-ratio", "0.75", "--expect-mapping", digest])
    assert not out.parent.exists()
    main(args + ["--expect-mapping", digest])
    published = json.loads(capsys.readouterr().out)
    moved = out.rename(tmp_path / "moved")
    verify = ["dataset", "verify-partition", "--index", str(source.path), "--partition", str(moved)]
    main(verify + ["--expect-mapping", digest])
    assert json.loads(capsys.readouterr().out) == published
    for wrong in ("0" * 64, ""):
        with pytest.raises(SystemExit, match="mapping"):
            main(verify + ["--expect-mapping", wrong])


@pytest.mark.parametrize("change", ["parameters", "report", "mapping", "child-index", "child-data",
                                    "parent-index", "parent-data", "forged-lineage"])
def test_reject_tampered_inputs_and_outputs(source, tmp_path, change):
    out = tmp_path / "split"
    report = partition(source.path, out, strategy="random")
    child = out / "train-index.json"
    if change == "parameters":
        report["seed"] = False  # Python equality alone would accept this as zero.
    elif change == "report":
        report["verified"] = 1
    elif change == "mapping":
        mapping = out / "mapping.jsonl"
        mapping.write_bytes(b"".join(reversed(mapping.read_bytes().splitlines(keepends=True))))
        report["mapping_sha256"] = hashlib.sha256(mapping.read_bytes()).hexdigest()
    elif change == "child-index":
        child.write_bytes((out / "test-index.json").read_bytes())
    elif change == "parent-index":
        data = json.loads(source.path.read_text())
        data["rows"][0]["frame_id"] = "0" * 64
        source.path.write_text(json.dumps(data))
    elif change == "forged-lineage":
        # Even a self-consistent rebuilt child must match the assigned parent.
        table = out / "train/sources.tsv"
        text = table.read_text()
        old = text.splitlines()[1].split("\t")[-1]
        table.write_text(text.replace(old, "0" * 64))
        child.unlink()
        rebuilt = build_index(out / "train", child)
        report["splits"]["train"].update(index_sha256=rebuilt.sha256, dataset_id=rebuilt.dataset_id)
    else:
        root = source.root if change == "parent-data" else out / "train"
        path = root / "set.000/energy.npy"
        np.save(path, np.load(path) + 1)
    (out / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError):
        verify_partition(source.path, out)


def test_changed_metadata_type_is_not_equal(source, tmp_path):
    parent = build_index(source.root, tmp_path / "typed.json", metadata={"enabled": True})
    out = tmp_path / "split"
    report = partition(parent.path, out, strategy="random")
    path = out / "train-index.json"
    path.unlink()
    rebuilt = build_index(out / "train", path, metadata={"enabled": 1})
    report["splits"]["train"].update(index_sha256=rebuilt.sha256, dataset_id=rebuilt.dataset_id)
    (out / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="metadata"):
        verify_partition(parent.path, out)
