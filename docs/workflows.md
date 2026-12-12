# Installation, data conversion and remote operations

Start with the [quick start](../README.md#try-a-complete-data-workflow).
The local conversion exercise uses synthetic data. Remote and evaluation
examples require your own resources, inputs and authorization.

## Offline installation

On an internet-connected system matching the destination Python, platform
and architecture, download the release wheel and its dependencies.

```bash
python -m pip download --only-binary=:all: --dest wheelhouse \
  'nnpgen[lmdb,analysis] @ https://github.com/Zhang-pchao/nnpgen/releases/download/v0.5.1/nnpgen-0.5.1-py3-none-any.whl'
```

Check the NNPGEN wheel against the release's `SHA256SUMS`. Verify the
dependencies separately. Transfer the wheelhouse to the destination and
activate a fresh virtual environment there.

```bash
python -m pip install --no-index --find-links wheelhouse 'nnpgen[lmdb,analysis]==0.5.1'
python -m pip check
nnpgen demo
```

## Portable configuration

From a source checkout, copy the example outside the checkout. Choose a new
private file and set permissions before adding any site values.

```bash
config_dir=$(mktemp -d)
cp examples/configs/cluster.example.toml "$config_dir/workflow.toml"
# Edit the copy for your site before using it for real work.
nnpgen --config "$config_dir/workflow.toml" config show
```

Command options override environment variables, which override TOML settings.
Review host aliases, paths, scheduler resources and templates on the target
machine. Keep credentials out of configuration files and shared reports.

## NPY and LMDB

### Convert training and validation data

Install the `lmdb` extra. Start from the [saved demo](../README.md#try-a-complete-data-workflow)
in a fresh directory. For this conversion exercise only, use the synthetic
test subset as the validation input. For actual model selection supply a
separate validation dataset and leave the final test set untouched.

```bash
set -euo pipefail
training=example/partition/train
validation=example/partition/test
type_map=H,O
for split in training validation; do
  root="$training"
  if [ "$split" = validation ]; then root="$validation"; fi
  nnpgen dataset build-manifest --root "$root" --relative-paths \
    --output "manifests/$split.tsv" --block "$split"
  nnpgen dataset convert-npy-to-lmdb --manifest "manifests/$split.tsv" \
    --type-map "$type_map" --output "datasets/lmdb/$split.lmdb" \
    --report "reports/$split-conversion.json"
  nnpgen dataset validate-lmdb --input "datasets/lmdb/$split.lmdb" \
    --full --output "reports/$split-validation.json"
  nnpgen dataset compare-npy-lmdb --manifest "manifests/$split.tsv" \
    --lmdb "datasets/lmdb/$split.lmdb" --output "reports/$split-comparison.json"
done
```

Use a common model-compatible type map for both splits. The example's
`H,O` belongs to the demo only. Verify the actual element ordering before
conversion. Relative manifests can move with their systems if the directory
layout is retained. Review all three reports for each split.
The converter targets the mixed-system DeepMD LMDB schema. It records
input identities and frame provenance, validates staged output and refuses
an existing target. The training setting `mix:N` specifies an atom budget.

## DeepMD evaluation

These examples use the validation paths from the LMDB example. Supply real
model-compatible data, a trained model and the appropriate DeePMD environment.
The synthetic conversion tests serialization only.

Use `dp-test` when DeePMD's native test implementation already provides the
needed aggregate metrics. The wrapper runs `dp test`, keeps the complete log,
parses the final weighted-average block and measures elapsed time and throughput.
It records the model hash, hashes of audited files and selected runtime settings. A single-file dataset or LMDB data file can be hashed directly.
For NPY trees, verify an index separately and include it with `--audit-input`.
A manifest alone cannot detect changes to the underlying NPY values.

```bash
nnpgen train dp-test \
  --pt-expt \
  --model models/model.pt2 \
  --system datasets/lmdb/validation.lmdb \
  --numb-test 0 \
  --chunk-atoms 20000 \
  --audit-input manifests/validation.tsv \
  --output-dir reports/native-test/model-a
```

`--numb-test 0` requests every frame. Omit `--pt-expt` for DeePMD backends that
use the regular `dp test` entry point. `--chunk-atoms` only sets
`DP_TEST_CHUNK_ATOMS`. Unsupported backends may ignore it. Existing log or
summary files are never overwritten.

Use `benchmark-predict` only when per-system or per-family metrics are needed.
It reads DPData/NPY systems directly, obtains the type map from the model by
default and batches by an atom budget. By default it accumulates squared errors
and counts without retaining predictions. Manifest `block` or `label` values
provide portable family names.

```bash
nnpgen train benchmark-predict \
  --manifest manifests/validation.tsv \
  --model models/model.pt2 \
  --model-label model-a \
  --chunk-atoms 20000 \
  --group-by block \
  --save-arrays \
  --output-root reports/detailed-test/model-a
```

The detailed report contains `summary.json`, `per_system.csv`, and
`per_family.csv`. Data or model errors fail closed unless
`--continue-on-error` is explicitly requested. This example retains predictions for
the plotting step. Omit `--save-arrays` if you only need summaries. Use a new
output directory when rerunning.

```bash
nnpgen train benchmark-plot \
  --arrays reports/detailed-test/model-a/benchmark_arrays.npz \
  --model-label model-a \
  --reference-label DFT \
  --output-dir reports/detailed-test/model-a/plots
```

Use the monitor to summarize campaign status.

```bash
nnpgen monitor summary \
  --manifest plans/dft_manifest.json \
  --run-root runs/stage1 \
  --xyz datasets/samples.xyz \
  --output reports/status.json
```

## ABACUS label collection and cross-method comparison

Convert only explicitly converged ABACUS single-point outputs. The converter
accepts one complete single-point result, converts its declared length unit, and records
every selected or skipped log. It restores source atom order when an
`atom-order.tsv` mapping is present next to a case directory.

```bash
nnpgen dataset abacus-to-dpdata \
  --input-root runs/deepks \
  --log-glob '**/OUT.ABACUS/running_scf.log' \
  --output-root datasets/deepks-npy \
  --type-map H O \
  --require-all-converged
```

Compare two atom-order-compatible NPY datasets. The report keeps the raw total
energy error, mean-offset-removed and first-frame-relative energy errors, force
component and vector-norm errors, per-element force errors, and per-frame TSV
records. Use `--plot` only when Matplotlib is installed.

```bash
nnpgen dataset compare-labels \
  --reference-root datasets/cp2k-m062x-npy \
  --prediction-root datasets/deepks-npy \
  --reference-name 'CP2K M06-2X' \
  --prediction-name 'ABACUS DeepKS' \
  --output-dir reports/deepks-vs-m062x \
  --require-geometry \
  --plot
```

## Remote operations

These examples require an existing manifest, accessible hosts and the correct
site-specific backends. Substitute the same named targets in all three commands.
The PBS adapter requires working PBS tools and a site policy. Single-host
Slurm uses the primary templates. Dual Slurm requires two distinct hosts.

**Check side effects before running.** An archive preview contacts remote hosts
and writes a local report. A recovery preview also queries the scheduler.
The MD submit command can launch work by default. Its dry run can still write
prepared files. Before an actual submission, the built-in MACE workflow checks
for a readable, nonempty model and refuses existing trajectory or final structure
outputs. This check does not load the model. If only post-processing failed,
review `nnpgen md submit-post --help` before retrying.

Remote targets are named at invocation time, so the same manifest can move
between clusters without code edits.

```bash
nnpgen dft archive \
  --manifest plans/dft_manifest.json \
  --remote primary=login.example:/work/project/dft \
  --remote secondary=other.example:/work/project/dft \
  --output-root datasets/dft-archive \
  --report-name preview.json \
  --dry-run

nnpgen monitor schedulers \
  --target primary=pbs@login.example:/work/project/dft \
  --target secondary=slurm@other.example:/work/project/dft \
  --output reports/schedulers.json

nnpgen dft recover \
  --manifest plans/dft_manifest.json \
  --remote primary=login.example:/work/project/dft \
  --remote secondary=other.example:/work/project/dft \
  --backend primary=pbs --backend secondary=slurm \
  --report reports/recovery-preview.json
# Add --apply only after reviewing the recovery report.
```

`monitor schedulers` reports physical jobs, unique `system/frame` task keys,
duplicates, running jobs, and queued jobs per backend. An unreachable scheduler
is reported as `unavailable` or `partial`, never as zero.

`archive` accepts a frame only when `tag_finished`, `POSCAR` and `OUTCAR` exist,
`tag_failed` is absent, and `OUTCAR` contains both the EDIFF convergence marker
and the normal VASP timing footer. It rejects converged task-key duplicates
across targets and stages each scan in a fresh audit directory.

After reviewing the dry-run report, rebuild and install a DP dataset with QA
and a timestamped rollback backup.

```bash
nnpgen dft archive \
  --manifest plans/dft_manifest.json \
  --remote primary=login.example:/work/project/dft \
  --remote secondary=other.example:/work/project/dft \
  --output-root datasets/dft-archive \
  --report-name install.json \
  --convert \
  --dataset-root datasets/dft-dpdata

nnpgen dataset validate-dpdata --dataset-root datasets/dft-dpdata
```

Read `summary`, `scan_errors` and `conversion.status` in
`datasets/dft-archive/install.json`. Partial archives can still be installed.
A skipped conversion creates no new validated dataset. A failed conversion
retains its report and exits nonzero. The validator checks converter summaries,
composition, RAW and NPY arrays, `type.raw` and `type_map.raw`.

Recovery updates the manifest only with `--apply` and no unresolved jobs.
An unknown target or a failed scheduler query needs investigation. Only use
`--allow-lost-target NAME` after independently confirming that no job can
still be running there. Provide different paths for the report and manifest.

For model-based distillation, the model checkpoint's type map is used for
inference while `--type-map` controls the written DP dataset.

```bash
nnpgen train predict-poscar \
  --input-root sampled-poscars \
  --model models/compressed.pb \
  --output-dir datasets/distilled \
  --type-map H,O,N,Si \
  --dft-manifest-glob 'plans/dft_*_manifest.json'
```

With `train predict-poscar`, remote scanning requires `--fallback-remote-scan`.
A missing manifest match alone does not open an SSH connection.
