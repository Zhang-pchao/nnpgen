# nnpgen

Prepare structures, check labels, build training data and audit model evaluations
for neural network potentials. The core CLI works without a GPU, scheduler or
model checkpoint. Install numerical backends only for the tasks you use.

**[Release 0.5.0](https://github.com/Zhang-pchao/nnpgen/releases/tag/v0.5.0)**
· [Data integrity guide](docs/data-integrity.md)
· [Upgrade guide](docs/upgrade-0.4.md) · [Analysis and force matching](docs/portable-analysis.md)
· [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

## Try a complete data workflow

Use a fresh directory and Python 3.9+ to install the tagged GitHub wheel.
The example uses the LMDB and analysis extras. For a smaller installation
choose the capabilities you need from the table below.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'nnpgen[lmdb,analysis] @ https://github.com/Zhang-pchao/nnpgen/releases/download/v0.5.0/nnpgen-0.5.0-py3-none-any.whl'
nnpgen --version
nnpgen doctor --require lmdb --require analysis
nnpgen demo --output example
```

The demo checks two synthetic systems with different local type orders and atom
counts. It indexes the inputs, checks quality, partitions by group, verifies
both sides and compares NPY with LMDB. Expect `PASS`, two frames per side,
four frames compared and zero maximum differences.
Two expected diagnostics illustrate why a valid split needs scientific review.
The held-out composition is absent from training (`WARN`), and a two-frame
series cannot estimate a lag-one correlation (`UNVERIFIED`).
Omit `--output` for a repeatable temporary check. A saved demo needs a new directory.
No external calculation runs. A successful comparison establishes data integrity
for this example only.

Recheck the saved split and compare its test frames against training data.

```bash
nnpgen dataset verify-partition --index example/index.json --partition example/partition
nnpgen dataset quality --index example/partition/test-index.json \
  --against example/partition/train-index.json --fail-on warning
nnpgen dataset similarity --index example/index.json --match-examples --select 1
```

For your own data, start with `nnpgen dataset provenance --root data --output index.json`.
Follow the [data integrity guide](docs/data-integrity.md) to annotate trajectories,
set quality criteria, preview a split and verify its frame mapping. Missing
source or group information makes a cross-check inconclusive.

## Review a dataset before training

| Question | Guide |
| --- | --- |
| Which input produced a frame? Are labels consistent? | [Provenance, quality and verified splitting](docs/data-integrity.md) |
| Are frames structurally close? Which frames add diversity? | [Periodic similarity and site matching](docs/similarity.md) |
| Are train and test frames too close in trajectory time? | [Lag correlations and boundary checks](docs/temporal.md) |
| Does training cover the test compositions and observed ranges? | [Distribution coverage](docs/coverage.md) |
| Which inputs, partition and evaluation belong to a checkpoint? | [Training records](docs/training-records.md) |

Keep a final test set sealed during model selection. Use development data to
calibrate screening settings and review flagged frames before changing a split.

## Choose an installation

From a checkout run `python -m pip install .` for the base CLI. To install a
capability, use `python -m pip install '.[lmdb]'` or combine extras such as
`'.[analysis,plot]'`. With the release URL above, change the extra inside
`nnpgen[...]`. For offline installation download the matching wheel, its
dependencies and `SHA256SUMS` on a compatible system first.

| Task | Extra | First command |
| --- | --- | --- |
| Check settings or summarize existing LAMMPS logs | base | `nnpgen train paired-benchmark --help` |
| Index, audit, convert or split DP NPY data | `dataset` | `nnpgen dataset inspect --help` |
| Convert, validate or compare LMDB | `lmdb` | `nnpgen demo` |
| Screen periodic structures or select diverse frames | `analysis` | `nnpgen dataset similarity --help` |
| Extract water geometry features | `analysis` | `nnpgen analysis water-extract --help` |
| Generate parity plots | `plot` | `nnpgen train benchmark-plot --help` |
| Build specialized SiO₂ geometries | `geo` | `nnpgen geo --help` |
| Sample with MACE | `md` | `nnpgen md prepare --help` |
| Evaluate a compatible potential | `deepmd` | `nnpgen train benchmark-predict --help` |
| Develop and test | `dev` | `python -m pytest -q` |

`nnpgen doctor --json` checks the interpreter, package versions, module discovery
and command availability on PATH. Optional modules may be absent. Use repeated
`--require` flags to make selected capabilities mandatory. Use `python -m nnpgen`
if the console command is missing from PATH. Run `nnpgen --debug ...` to see
full tracebacks. Backend compatibility, accelerator support, job submission and
model accuracy need separate tests. Site tools such as VASP, Packmol, SSH, rsync
and schedulers must be provided by your environment.

## Command groups

```bash
nnpgen --help
nnpgen md --help
nnpgen dft --help
nnpgen dataset --help
nnpgen geo --help
nnpgen train --help
nnpgen analysis --help
nnpgen monitor --help
```

- `md`: prepare, submit, monitor, and post-process MD frames.
- `dft`: plan, prepare, submit, monitor, archive, recover, and convert DFT data.
- `dataset`: inspect, split, validate, and convert DP, EXTXYZ, NPY, and LMDB datasets.
- `geo`: build reusable structure/solvent geometries, including the SiO₂
  nanobubble builder.
- `train`: prepare fine-tuning inputs and benchmark predictions.
- `analysis`: extract structural features and compare arbitrary data groups.
- `monitor`: summarize workflow state or run the optional watchdog.

## End-to-end dataset workflow

The public workflow is organized by intent rather than numbered stages:

```text
MD or POSCAR sampling
  -> DFT task preparation and execution
  -> PBS/Slurm scheduler monitoring
  -> convergence-qualified VASP archive
  -> validated Deep Potential dataset
  -> provenance, quality audit, partition and overlap checks
  -> distillation prediction and training helpers
```

Commands remain dry-run or read-only where the underlying operation supports
it. Scheduler hosts, run roots, templates, models, and output paths are always
provided by configuration or command-line arguments.

## Portable configuration

Public defaults use the current working directory. Supply real paths, model
locations, scheduler hosts, and environments through explicit arguments,
environment variables, or a copied TOML file:

```bash
cp examples/configs/cluster.example.toml my-workflow.toml
# Edit my-workflow.toml with paths for your own environment.
nnpgen --config my-workflow.toml config show
```

Never commit a config containing credentials or organization-specific host
details. Keep those values in a private, ignored file or in environment
variables.

## Generic DFT operations

Remote targets are named at invocation time, so the same manifest can move
between clusters without code edits:

```bash
nnpgen dft archive \
  --manifest plans/dft_manifest.json \
  --remote primary=login.example:/work/project/dft \
  --remote secondary=other.example:/work/project/dft \
  --output-root datasets/dft-archive \
  --dry-run

nnpgen monitor schedulers \
  --target primary=pbs@login.example:/work/project/dft \
  --target secondary=slurm@other.example:/work/project/dft \
  --output reports/schedulers.json

nnpgen dft recover \
  --manifest plans/dft_manifest.json \
  --remote primary=login.example:/work/project/dft \
  --backend primary=slurm
# Add --apply only after reviewing the recovery report.
```

`monitor schedulers` reports physical jobs, unique `system/frame` task keys,
duplicates, running jobs, and queued jobs per backend. An unreachable scheduler
is reported as `unavailable` or `partial`, never as zero.

`archive` accepts a frame only when `tag_finished` and `OUTCAR` exist,
`tag_failed` is absent, and `OUTCAR` contains both the EDIFF convergence marker
and the normal VASP timing footer. It rejects converged task-key duplicates
across targets and stages each scan in a fresh audit directory.

After reviewing the dry-run report, rebuild and install a DP dataset with QA
and a timestamped rollback backup:

```bash
nnpgen dft archive \
  --manifest plans/dft_manifest.json \
  --remote primary=login.example:/work/project/dft \
  --remote secondary=other.example:/work/project/dft \
  --output-root datasets/dft-archive \
  --convert \
  --dataset-root datasets/dft-dpdata

nnpgen dataset validate-dpdata --dataset-root datasets/dft-dpdata
```

The validator checks converter summaries, composition identities, RAW and NPY
frame counts, `set.000`, `type.raw`, and `type_map.raw` before installation.
`recover` preserves active jobs and explicit failures; it only changes a
manifest when `--apply` is supplied. Use `--allow-lost-target NAME` only after
confirming that a target's scheduler is genuinely unavailable.

For model-based distillation, the model checkpoint's type map is used for
inference while `--type-map` controls the written DP dataset:

```bash
nnpgen train predict-poscar \
  --input-root sampled-poscars \
  --model models/compressed.pb \
  --output-dir datasets/distilled \
  --type-map H,O,N,Si \
  --dft-manifest-glob 'plans/dft_*_manifest.json'
```

## NPY/LMDB dataset workflow

### ABACUS label collection and cross-method comparison

Convert only explicitly converged ABACUS single-point outputs. The converter
accepts one complete single-point result, converts its declared length unit, and records
every selected or skipped log, and restores source atom order when an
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

The LMDB commands target the DPA4C/DeepMD mixed-system schema and keep the
source manifest, type map, system order, and frame provenance in metadata.
LMDB support is optional; install it with `.[lmdb]`.

```bash
nnpgen dataset inspect \
  --root datasets/train \
  --root datasets/validation \
  --output reports/dataset-inspection.json \
  --manifest reports/dataset-systems.tsv

nnpgen dataset build-manifest \
  --root datasets/train \
  --output manifests/training.tsv \
  --block training \
  --label dft

nnpgen dataset convert-npy-to-lmdb \
  --manifest manifests/training.tsv \
  --output datasets/lmdb/training.lmdb \
  --report reports/training-lmdb.json

nnpgen dataset validate-lmdb \
  --input datasets/lmdb/training.lmdb \
  --output reports/training-lmdb-validation.json \
  --full

nnpgen dataset compare-npy-lmdb \
  --manifest manifests/training.tsv \
  --lmdb datasets/lmdb/training.lmdb \
  --output reports/training-lmdb-compare.json
```

The converter refuses existing output directories, writes through a staging
directory, and performs a source-manifest/hash and frame-count audit. It does
not embed cluster paths, scheduler defaults, model checkpoints, or sampling
probabilities in the package. Use a project-local manifest or configuration for
those values. `mix:N` remains a training-time atom budget; it is not a frame
count and is intentionally outside the conversion command.

## DeepMD evaluation

Use `dp-test` when DeePMD's native test implementation already provides the
needed aggregate metrics. The wrapper does not reimplement inference or error
definitions: it runs `dp test`, keeps the complete log, parses the final
weighted-average block, measures wall time and frames per second, and records
the model/data hashes and selected runtime settings.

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
`DP_TEST_CHUNK_ATOMS`; unsupported backends may ignore it. Existing log or
summary files are never overwritten.

Use `benchmark-predict` only when per-system or per-family metrics are needed.
It reads DPData/NPY systems directly, obtains the type map from the model by
default, batches by an atom budget, and aggregates SSE/count values without
retaining predictions in memory. Manifest `block` or `label` values provide
portable family names.

```bash
nnpgen train benchmark-predict \
  --manifest manifests/validation.tsv \
  --model models/model.pt2 \
  --model-label model-a \
  --chunk-atoms 20000 \
  --group-by block \
  --output-root reports/detailed-test/model-a
```

The detailed report contains `summary.json`, `per_system.csv`, and
`per_family.csv`. Data or model errors fail closed unless
`--continue-on-error` is explicitly requested. Add `--save-arrays` only when
parity plots are required:

```bash
nnpgen train benchmark-plot \
  --arrays reports/detailed-test/model-a/benchmark_arrays.npz \
  --model-label model-a \
  --reference-label DFT \
  --output-dir reports/detailed-test/model-a/plots
```

Remote fallback scans are opt-in through `--fallback-remote-scan`; prediction
does not open SSH connections merely because no manifest matched.

For campaign-level status:

```bash
nnpgen monitor summary \
  --manifest plans/dft_manifest.json \
  --run-root runs/stage1 \
  --xyz datasets/samples.xyz \
  --output reports/status.json
```

## Development and hygiene checks

```bash
python -m pip install -e ".[dev]"
pytest
python -m compileall src
```

Before publishing, verify that generated artifacts and private values are
absent from the Git-tracked files:

```bash
git ls-files | rg '(__pycache__|\.pyc$|\.bak|OUTCAR$|CONTCAR$|\.npy$|\.npz$)'
rg -n -i '(/home/|/data/|@[^ ]+:[^ ]+|token|password|secret)' $(git ls-files)
```

The second check is a review aid; inspect matches rather than blindly deleting
generic documentation examples.

## Extension rules

New functionality should live under a domain package (`geo`, `md`, `dft`,
`dataset`, `analysis`, `train`, or `monitor`) with a small CLI adapter, explicit paths and
parameters, deterministic summaries, and tests for pure logic. Keep cluster
integration behind arguments/configuration, use descriptive generic names,
and do not copy timestamped backups or one-off campaign scripts into `src/`.

## Reusable analysis and force matching

```bash
nnpgen train paired-benchmark --help
nnpgen dataset force-records-to-lmdb --help
nnpgen analysis water-extract --help
nnpgen analysis water-compare --help
```

These commands take explicit paths, types, groups and protocols. Model weights,
teacher identities, job resources and project conclusions stay in the consuming
project. See the [portable interface guide](docs/portable-analysis.md) for input
schemas, optional dependencies and migration details. The [silica junction
API](README_sio2_junction.md) is an optional chemistry-specific geometry helper.
