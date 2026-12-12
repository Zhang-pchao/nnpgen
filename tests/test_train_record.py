"""Training records bind data, model and reports without asserting model execution."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from nnpgen.dataset.partition import partition
from nnpgen.dataset.provenance import _digest, build_index
from nnpgen.dataset.quality import quality_report
from nnpgen.train import record


@pytest.fixture
def bundle(tmp_path):
    base = tmp_path / "bundle"
    parent = base / "raw"
    folder = parent / "set.000"
    folder.mkdir(parents=True)
    (parent / "type.raw").write_text("0\n")
    (parent / "type_map.raw").write_text("Fe\n")
    coordinates = np.arange(12, dtype=float).reshape(4, 3) / 10
    np.save(folder / "coord.npy", coordinates)
    np.save(folder / "force.npy", -coordinates)
    np.save(folder / "energy.npy", np.arange(4, dtype=float))
    np.save(folder / "box.npy", np.tile(5 * np.eye(3), (4, 1, 1)))
    index = base / "index.json"
    build_index(parent, index, metadata={"label_method": "synthetic", "private_note": "do not copy"})
    split = base / "split"
    partition(index, split, strategy="random", seed=10, test_ratio=0.5)
    model, config = base / "weights.bin", base / "settings.yaml"
    model.write_bytes(b"temporary model bytes")
    config.write_bytes(b"arbitrary input bytes \x80")
    return dict(index=index, partition=split, model=model, training_config=config,
                output=base / "records" / "record.json", label_method="synthetic", seed=33,
                runtime={"engine": "1.0+cpu"})


def _evaluation(bundle):
    split = json.loads((bundle["partition"] / "report.json").read_text())
    return dict(schema="nnpgen.evaluation.v1", dataset_id=split["splits"]["test"]["dataset_id"],
                model_sha256=hashlib.sha256(bundle["model"].read_bytes()).hexdigest(),
                frames_tested=split["frames_test"], metrics={"synthetic_error": 0.05})


def test_verify_record_after_move_and_pin_old_id(bundle):
    split = bundle["partition"]
    base = split.parent
    qa = base / "check.json"
    quality_report(split / "test-index.json", against=split / "train-index.json", output=qa)
    evaluation = base / "results.json"
    evaluation.write_text(json.dumps(_evaluation(bundle)))
    data = record.create_record(**bundle, quality=qa, evaluation=evaluation)
    assert data["quality"]["status"] == "UNVERIFIED"
    assert not data["evaluation"]["metrics_recomputed"] and not data["training_execution_verified"]
    assert data["declared"]["seed"] == 33
    assert data["recorder_versions"]["numpy"] == np.__version__
    assert all(not Path(v).is_absolute() for v in data["paths"].values())
    text = bundle["output"].read_text()
    for private in (str(base), "do not copy", "arbitrary input bytes", "temporary model bytes", "synthetic_error"):
        assert private not in text
    with pytest.raises(FileExistsError):
        record.create_record(**bundle)
    moved = base.rename(base.with_name("moved"))
    path = moved / "records/record.json"
    assert record.verify_record(path, expect_id=data["record_id"]) == data
    with pytest.raises(ValueError, match="expect-id"):
        record.verify_record(path, expect_id="0" * 64)
    results = moved / "results.json"
    results.write_text(results.read_text() + "\n")
    with pytest.raises(ValueError, match="artifacts"):
        record.verify_record(path)


@pytest.mark.parametrize("file", ["model", "training_config", "mapping", "train-array", "parent-array"])
def test_changed_inputs_invalidate_record(bundle, file):
    record.create_record(**bundle)
    paths = {
        "mapping": bundle["partition"] / "mapping.jsonl",
        "train-array": bundle["partition"] / "train/set.000/energy.npy",
        "parent-array": bundle["index"].parent / "raw/set.000/energy.npy",
    }
    changed = paths[file] if file in paths else bundle[file]
    if changed.suffix == ".npy":
        np.save(changed, np.load(changed) + 1)
    else:
        changed.write_bytes(changed.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        record.verify_record(bundle["output"])


def test_reject_tampered_qa_or_unrelated_evaluation(bundle):
    qa = bundle["index"].parent / "quality.json"
    report = quality_report(bundle["index"])
    report["status"] = "FAIL"
    qa.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Quality report"):
        record.create_record(**bundle, quality=qa)
    evaluation = _evaluation(bundle)
    for change in (dict(frames_tested=1), dict(dataset_id="x"), dict(model_sha256="x"),
                   dict(status="FAIL"), dict(metrics={"score": True}), dict(metrics={})):
        qa.write_text(json.dumps(dict(evaluation, **change)))
        with pytest.raises(ValueError):
            record.create_record(**bundle, evaluation=qa)
    assert not bundle["output"].exists()


def test_native_evaluation_requires_held_out_index_and_model(bundle):
    split = bundle["partition"]
    path = split.parent / "summary.json"
    report = _evaluation(bundle)
    del report["dataset_id"]
    report.update(schema="nnpgen.deepmd-test.v1", system=str(split / "test"),
                  status="PASS", returncode=0, all_frames_requested=True, numb_test=0, input_sha256={})
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="audit-input"):
        record.create_record(**bundle, evaluation=path)
    index = split / "test-index.json"
    report["input_sha256"][str(index)] = hashlib.sha256(index.read_bytes()).hexdigest()
    path.write_text(json.dumps(report))
    data = record.create_record(**bundle, evaluation=path)
    assert data["evaluation"]["frames_tested"] == 2
    assert str(split) not in bundle["output"].read_text()


def test_declarations_and_claims_are_distinct_from_verified_facts(bundle):
    for change in (dict(label_method="other"), dict(seed=True), dict(runtime={"pkg": "/path"}),
                   dict(model=bundle["training_config"]), dict(output=bundle["partition"] / "record.json")):
        with pytest.raises(ValueError):
            record.create_record(**dict(bundle, **change))
    data = record.create_record(**bundle)
    data.pop("record_id")
    data["training_execution_verified"] = True
    data["record_id"] = _digest(data)
    bundle["output"].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="artifacts"):
        record.verify_record(bundle["output"])


def test_mutated_mapping_during_creation_never_publishes(bundle, monkeypatch):
    verify = record.verify_partition

    def verify_then_mutate(index, folder):
        report = verify(index, folder)
        (folder / "mapping.jsonl").write_text("changed\n")
        return report

    monkeypatch.setattr(record, "verify_partition", verify_then_mutate)
    with pytest.raises(ValueError, match="input changed"):
        record.create_record(**bundle)
    assert not bundle["output"].exists()
