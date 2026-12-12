# Link a training artifact to a dataset

Use `train record` after collecting a model or single-file checkpoint, its training
configuration and a [verified partition](data-integrity.md). The command reads
the artifacts in place. It writes a new JSON record with relative paths, file
SHA-256 digests, parent and split dataset IDs, the exact frame mapping digest
and the original recorder versions. It does not launch a training job or load
model code.

## Run a portable example

Use a fresh working directory with NNPGEN installed. Training records require
the `dataset` extra. A partition with structural guards also needs `analysis`. This example also uses `lmdb` for the offline demo.
The two small placeholder files exercise integrity checks only. No fitting or
evaluation takes place.

```bash
set -euo pipefail
nnpgen demo --output bundle
printf 'demo configuration\n' > bundle/settings.txt
printf 'demo checkpoint\n' > bundle/checkpoint.bin
nnpgen train record --index bundle/index.json --partition bundle/partition \
  --training-config bundle/settings.txt --model bundle/checkpoint.bin \
  --seed 42 --label-method synthetic --runtime example-engine=1.0 \
  --quality bundle/overlap.json --output bundle/training.json > receipt.json
pinned=$(python -c 'import json; print(json.load(open("receipt.json"))["record_id"])')
mv bundle moved
nnpgen train verify-record --record moved/training.json --expect-id "$pinned"
```

Both commands should report the same `record_id`. Keep a trusted copy of the
ID independently of the bundle. The adjacent receipt above is for demonstration.
A saved record can be rewritten and hashed again, so a self-consistent file
alone cannot authenticate its author. Move the record, indexes, original data,
partition and artifacts together, preserving their relative locations.

## Record a real experiment

* Use the parent index from `dataset provenance` and the directory produced by
  `dataset partition`. Each command runs the partition verifier. It checks the
  parent, both child indexes and arrays, the assignment policy, mapping and
  per-frame correspondence. Keep all inputs immutable during these checks.
* Supply one nonempty model file with `--model` or `--checkpoint` and the exact
  input file with `--training-config`. Any file format is accepted. The record
  includes hashes only. Paths and declarations can still be sensitive.
* `--seed` declares the training seed, independently of the partition seed.
  `--label-method` is a short human label. It must match the parent index's
  `label_method` or `labeling_method` string if present. Keep detailed labeling settings and units
  in the parent's metadata. Its complete digest is bound in the record.
* Repeat `--runtime PACKAGE=VERSION` to declare training software versions.
  The Python, NumPy and NNPGEN versions in `recorder_versions` describe the
  process that created the record. Verification preserves them across moves.
* Optional `--quality` accepts one NNPGEN quality report for the parent,
  train or test index, including cross-checks involving those indexes.
  NNPGEN recomputes the recorded checks and compares every field. Distance
  checks require ASE. A matching report can still contain failed checks.
  Inspect `quality.status` and `quality.policy_failed` separately.
* Choose a new `--output` path outside the parent dataset and partition.
  Use one record per artifact and configuration.

## Attach an evaluation report

Use `--evaluation` with a full test-set report in either format.

1. For DeePMD's native `train dp-test` summary, evaluate the NPY test directory
   with `--system split/test --numb-test 0 --audit-input split/test-index.json`,
   replacing `split` with your partition directory. Supply the resulting
   `summary.json`. The command checks the successful status, matching model
   hash, audited sibling test-index hash and full test count.
2. For another evaluator, export the five fields below to a JSON file.
   Use the test dataset ID and frame count from the evaluator's own inputs,
   the SHA-256 of the evaluated artifact and finite numeric metrics with
   explicit units. This illustrative schema uses placeholders.

```json
{
  "schema": "nnpgen.evaluation.v1",
  "dataset_id": "<test dataset ID>",
  "model_sha256": "<evaluated file SHA-256>",
  "frames_tested": 12,
  "metrics": {"force_rmse_eV_per_A": 0.01}
}
```

The record binds the report bytes and checks declared identities and frame
counts. It cannot prove which frames the evaluator used or recompute the
metrics. The report carries `metrics_recomputed: false`, and every record
carries `training_execution_verified: false`. Matching checksums cannot prove
which configuration, seed or dataset trained a model, establish convergence
or determine physical accuracy.
