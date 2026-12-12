"""Portable bindings between a verified partition and declared training artifacts."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
from pathlib import Path

from .. import __version__
from ..dataset.provenance import _canonical, _digest, _file_hash, _object
from ..dataset.quality import quality_report
from ..dataset.verify_partition import verify_partition
from ..utils import write_new_json


SCHEMA = "nnpgen.training-record.v1"
REQUIRED = {"index", "partition", "training_config", "model"}
OPTIONAL = {"quality", "evaluation"}


def _versions(values):
    if not isinstance(values, dict) or any(
        not isinstance(k, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", k)
        or not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+!-]*", v)
        for k, v in values.items()
    ):
        raise ValueError("Use package names and version tokens, without paths")
    return values


def _declarations(seed, label_method, runtime):
    if type(seed) is not int:
        raise ValueError("Training seed must be an integer")
    if (not isinstance(label_method, str) or not label_method.strip()
            or not label_method.isprintable() or label_method != label_method.strip()
            or re.search(r"(^|[\s=:(])[/~]|\\", label_method)):
        raise ValueError("Use a nonempty, single-line label method without paths")
    return {"seed": seed, "label_method": label_method, "runtime": _versions(runtime)}


def _quality(path, indexes, split):
    """Recompute the report, including its coverage, findings and exit policy."""
    report = _object(path.read_bytes(), "quality report")
    lookup = {split["index_sha256"]: "parent"}
    lookup.update({side["index_sha256"]: name for name, side in split["splits"].items()})

    def role(ref):
        if (not isinstance(ref, dict) or not isinstance(ref.get("sha256"), str)
                or ref["sha256"] not in lookup):
            raise ValueError("Quality report references an unrelated index")
        return lookup[ref["sha256"]]

    primary = role(report.get("index"))
    against = None if report.get("against") is None else role(report["against"])
    thresholds = report.get("thresholds")
    if not isinstance(thresholds, dict) or any(
        value is not None and type(value) not in (int, float) for value in thresholds.values()
    ):
        raise ValueError("Expected a dataset quality report with numeric thresholds")
    actual = quality_report(
        indexes[primary], against=indexes.get(against),
        max_force=thresholds.get("max_force_eV_per_A"), min_distance=thresholds.get("min_distance_A"),
        max_examples=report.get("max_examples"), fail_on=report.get("fail_on"),
    )
    if _canonical(actual) != _canonical(report):
        raise ValueError("Quality report does not match the recomputed checks")
    return dict(index=primary, against=against, status=actual["status"], policy_failed=actual["policy_failed"])


def _evaluation(path, model_sha256, test):
    """Validate reported identities and scope without running a model."""
    report = _object(path.read_bytes(), "evaluation report")
    frames = report.get("frames_tested")
    metrics = report.get("metrics")
    if report.get("model_sha256") != model_sha256:
        raise ValueError("Evaluation model checksum mismatch")
    if type(frames) is not int or frames != test["frames"]:
        raise ValueError("Evaluation must cover the entire test split")
    if not isinstance(metrics, dict) or not metrics or any(
        not key.strip() or type(value) not in (int, float) or not math.isfinite(value)
        for key, value in metrics.items()
    ):
        raise ValueError("Expected finite, named evaluation metrics")
    schema = report.get("schema")
    if schema == "nnpgen.evaluation.v1":
        expected = {"schema", "model_sha256", "dataset_id", "frames_tested", "metrics"}
        if set(report) != expected or report.get("dataset_id") != test["dataset_id"]:
            raise ValueError("Expected the exact evaluation fields and verified test dataset_id")
    elif schema == "nnpgen.deepmd-test.v1":
        # Match paths *within the saved report* so that a moved bundle still verifies.
        system = report.get("system")
        audit = report.get("input_sha256")
        if (report.get("status") != "PASS" or report.get("all_frames_requested") is not True
                or any(type(report.get(k)) is not int or report[k] != 0 for k in ("returncode", "numb_test"))
                or report.get("dataset_id", test["dataset_id"]) != test["dataset_id"]
                or not isinstance(system, str) or Path(system).name != "test"
                or not isinstance(audit, dict)
                or audit.get(str(Path(system).parent / test["index"])) != test["index_sha256"]):
            raise ValueError("Use a successful dp-test on partition/test with --audit-input partition/test-index.json")
    else:
        raise ValueError("Unsupported evaluation schema")
    return dict(schema=schema, frames_tested=frames, metrics_recomputed=False)


def _signature(path):
    info = path.stat()
    if not path.is_file() or not info.st_size:
        raise ValueError(f"Expected a nonempty file: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _snapshot(output, paths, declared, recorder):
    if not isinstance(paths, dict) or not REQUIRED <= paths.keys() <= REQUIRED | OPTIONAL:
        raise ValueError("Missing or unexpected training record paths")
    if not isinstance(declared, dict):
        raise ValueError("Missing training declarations")
    declared = _declarations(declared.get("seed"), declared.get("label_method"), declared.get("runtime"))
    if set(_versions(recorder)) != {"python", "nnpgen", "numpy"}:
        raise ValueError("Incomplete recorder versions")
    folder = paths["partition"]
    if not folder.is_dir() or output.is_relative_to(folder):
        raise ValueError("Choose a record outside the partition directory")
    files = {k: v for k, v in paths.items() if k != "partition"}
    files["partition_report"] = folder / "report.json"
    watched = dict(files, mapping=folder / "mapping.jsonl", train_index=folder / "train-index.json",
                   test_index=folder / "test-index.json")
    before = {k: _signature(v) for k, v in watched.items()}
    if len({sig[:2] for sig in before.values()}) != len(watched):
        raise ValueError("Use distinct files for the index, model, configuration and reports")

    hashes = {k: _file_hash(v) for k, v in files.items() if k != "index"}
    split = verify_partition(paths["index"], folder)
    train, test = split["splits"]["train"], split["splits"]["test"]
    indexes = {"parent": paths["index"], "train": folder / train["index"], "test": folder / test["index"]}
    with paths["index"].open(encoding="utf-8") as handle:
        parent = json.load(handle)
    if output.is_relative_to((paths["index"].parent / parent["root"]).resolve()):
        raise ValueError("Write the record outside the parent dataset")
    metadata = parent["metadata"]
    del parent
    if any(metadata[k] != declared["label_method"]
           for k in ("label_method", "labeling_method") if k in metadata):
        raise ValueError("Declared label method differs from the parent index")

    hashes.update(index=split["index_sha256"], train_index=train["index_sha256"], test_index=test["index_sha256"])
    qa = _quality(paths["quality"], indexes, split) if "quality" in paths else None
    evaluation = _evaluation(paths["evaluation"], hashes["model"], test) if "evaluation" in paths else None
    if before != {k: _signature(v) for k, v in watched.items()}:
        raise ValueError("An input changed while recording training artifacts")
    return {
        "schema": SCHEMA,
        "paths": {k: os.path.relpath(v, output.parent) for k, v in paths.items()},
        "dataset_id": split["dataset_id"], "train_id": train["dataset_id"], "test_id": test["dataset_id"],
        "mapping_sha256": split["mapping_sha256"], "sha256": hashes,
        "parent_metadata_sha256": _digest(metadata), "declared": declared,
        "recorder_versions": recorder, "quality": qa, "evaluation": evaluation,
        "training_execution_verified": False,
    }


def create_record(index, partition, model, training_config, output, *, seed, label_method,
                  runtime=None, quality=None, evaluation=None):
    """Verify inputs, then publish a new record without copying their contents."""
    import numpy as np

    output = Path(output).expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new record path: {output}")
    output = output.resolve()
    inputs = dict(index=index, partition=partition, model=model, training_config=training_config,
                  quality=quality, evaluation=evaluation)
    paths = {key: Path(value).expanduser().resolve(strict=True) for key, value in inputs.items() if value is not None}
    declared = _declarations(seed, label_method, {} if runtime is None else runtime)
    versions = dict(python=platform.python_version(), nnpgen=__version__, numpy=np.__version__)
    data = _snapshot(output, paths, declared, versions)
    data["record_id"] = _digest(data)
    write_new_json(output, data)
    return data


def verify_record(record, *, expect_id=None):
    """Rebuild the complete record while retaining its original runtime declarations."""
    path = Path(record).expanduser().resolve(strict=True)
    data = _object(path.read_bytes(), "training record")
    record_id = data.pop("record_id", None)
    if data.get("schema") != SCHEMA or record_id != _digest(data):
        raise ValueError("Invalid training record schema or record_id")
    if expect_id is not None and record_id != expect_id:
        raise ValueError("Training record differs from --expect-id")
    saved = data.get("paths")
    if not isinstance(saved, dict) or any(
        not isinstance(value, str) or not value or Path(value).is_absolute() for value in saved.values()
    ):
        raise ValueError("Training record requires relative paths")
    paths = {k: (path.parent / v).resolve(strict=True) for k, v in saved.items()}
    live = _snapshot(path, paths, data.get("declared"), data.get("recorder_versions"))
    if _canonical(data) != _canonical(live):
        raise ValueError("Training record differs from the verified partition or artifacts")
    return dict(live, record_id=record_id)


def add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--index", type=Path, required=True, help="Verified parent dataset index.")
    parser.add_argument("--partition", type=Path, required=True, help="Published partition directory.")
    parser.add_argument("--model", "--checkpoint", type=Path, required=True, help="Single model or checkpoint file.")
    parser.add_argument("--training-config", type=Path, required=True, help="Training input file, any format.")
    parser.add_argument("--seed", type=int, required=True, help="Declared training seed, independent of the split seed.")
    parser.add_argument("--label-method", required=True, help="Declared label method. Match parent label_method if present.")
    parser.add_argument("--runtime", action="append", default=[], metavar="PACKAGE=VERSION",
                        help="Declare a training runtime version. Repeat for other packages.")
    parser.add_argument("--quality", type=Path, help="Dataset quality JSON to recompute and bind.")
    parser.add_argument("--evaluation", type=Path, help="Full test evaluation JSON naming this model and test dataset.")
    parser.add_argument("--output", type=Path, required=True, help="New JSON record outside both datasets.")


def _print(data):
    keys = ("record_id", "dataset_id", "train_id", "test_id", "mapping_sha256",
            "quality", "evaluation", "training_execution_verified")
    result = {k: data[k] for k in keys}
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def run(args):
    versions = {}
    for token in args.runtime:
        name, _, version = token.partition("=")
        if name in versions:
            raise ValueError(f"Duplicate runtime version: {name}")
        versions[name] = version
    return _print(create_record(args.index, args.partition, args.model, args.training_config,
                                args.output, seed=args.seed, label_method=args.label_method,
                                runtime=versions, quality=args.quality, evaluation=args.evaluation))


def add_verify_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--record", type=Path, required=True, help="Training record to recheck.")
    parser.add_argument("--expect-id", help="Require an independently saved training record ID.")


def run_verify(args):
    return _print(verify_record(args.record, expect_id=args.expect_id))
