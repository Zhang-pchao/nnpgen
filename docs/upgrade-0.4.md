# Upgrading from 0.3 to 0.4

## Start in a separate environment

Keep a pinned environment for existing jobs. Use the [quick start](../README.md)
in a new environment and compare `nnpgen --version` with `nnpgen doctor --json`.
If the distribution differs from the imported code, check the reported interpreter.
Developers can refresh that interpreter with `python -m pip install -e '.[dev]'`
from the repository. Doctor only checks local discovery. Run `nnpgen demo` with
the LMDB extra to exercise numerical imports and serialization.

## Move from the demo to a real dataset

A fixed-type periodic system has `type.raw`, `type_map.raw` and one or more
`set.*` directories. Each set contains `coord.npy`, `force.npy`, `box.npy`
and `energy.npy`. Virials are optional. Use whitespace-separated type names
and zero-based integer type indices. Use the same units and atom order in every
frame. NPY files carry no unit declaration. Independently confirm the source
units, periodicity and labeling protocol. If you have not kept the quick-start
outputs, run `nnpgen demo --output example` in a fresh directory first.

```bash
nnpgen dataset inspect --root example/source --relative-paths \
  --manifest example/review.tsv --output example/review.json
nnpgen dataset split-train-test --source-root example/source \
  --train-root example/train --test-root example/test \
  --summary-path example/split.json --seed 7 --test-ratio 0.5 --dry-run
```

The commands work with a direct system or a parent directory. Remove
`--dry-run` to create train and test outputs. Sampling is per set and the
report contains zero-based test indices. For correlated trajectories or
related structures, design a project-specific holdout before splitting.
The random split does not ensure statistical independence.

- `inspect` reports unsupported extra arrays. Missing systems, empty roots,
  invalid type indices, incompatible shapes and NaN/Inf fail inspection.
  Invalid inputs produce no new manifest. `validate-dpdata` specifically audits
  the VASP converter summary, composition, RAW and `set.000` arrays.
- `--relative-paths` makes `system_path` relative to the TSV location. Move the
  TSV and source tree together, keeping their relative layout. Existing absolute
  manifests remain readable. Reports and LMDB metadata can contain absolute
  provenance paths. Review them before sharing.
- New manifests record SHA-256 for `type.raw` and `type_map.raw`. The manifest
  hash does not fingerprint every NPY value. Keep inputs immutable during an
  operation. Run `validate-lmdb --full` for all stored frames and
  `compare-npy-lmdb` for frame-by-frame source agreement. A sampled check is
  labeled as such. When converting a prefix, pass the same
  `--max-frames-per-system` to comparison. Numeric tolerance never applies to
  atom identities.
- LMDB conversion and splitting reject unsupported extra NPY labels. The
  periodic workflow rejects `nopbc`. For force-only learning use the
  [explicit NPZ contract](portable-analysis.md#force-only-records).
  EXTXYZ export honors `nopbc` and omits absent energies. Supply `--output-xyz`
  to keep the XYZ and its summary outside the original dataset.
- Use new paths for manifests, reports and converted datasets. Splitting with
  `--clean-target` retains sibling backups. `--sync-source` needs a new cache.
  `train sync-dataset --dry-run` prints a plan. Its opt-in `--delete` applies to
  train and test targets. Verify remote paths and ownership before using it.

## Keep training and evaluation consistent

`train fill-finetune-systems` discovers directories containing `set.*`, including
one directly supplied system. It rejects train and validation roots that share a
system. Try `--dry-run`, then specify `--output-json` for a new training file.
Without this option it updates the input with a backup by default.

`train predict-poscar` reads the model map for inference. Use `--type-map` for a
different output map. Specify `--frame-glob` for custom directory layouts.
`dataset vasp-to-dpdata` accepts `--frame-glob .` for a single directory and
infers type order by first appearance across selected POSCAR files unless
`--type-order` is supplied. Check and record the map when reproducing earlier
work. `NNPGEN_ELEMENT_ORDER` provides a comma-separated element preference
for POSCAR writers and selected adapters.

`dataset compare-labels` checks coordinates and cells when both inputs have
them. Add `--require-geometry` to require both fields. A failed or partial
evaluation warrants investigation. With `train benchmark-predict --continue-on-error`,
plots and summary metrics include only complete systems. `benchmark-plot --seed`
and `--max-points` affect display sampling only.

## Review orchestration before running

Precedence is command options, environment, TOML, then defaults. `[paths].project_root`
supplies default run, plan, pool and model locations. `[dft].vasp_root` supplies
the default remote VASP subdirectories. Unknown settings fail early. Use
`nnpgen --config project.toml config show` before preparing jobs.

- `md prepare` writes inputs. `md submit` can launch work. Partition, QoS and
  walltime can be supplied explicitly. A CPU request omits GPU directives.
  Conda activation is optional. SiO₂ replay scripts use Python on PATH by default.
- Initial structures and trajectories are retained by default. Inspect the
  options for `md submit-post` and `md postprocess` before enabling cleanup.
  Use a fresh pool even with `--force`. Pooled completion requires a nonempty
  file and the `pooled_written` record. `md status` needs `--cancel-stuck-posts`
  to cancel blocked post jobs.
- PBS preparation uses explicit resource settings, a fresh run directory and
  the full ordered composition. `--clean-target` moves the previous run to a
  backup. `dft convert-dataset` uses the bundled converter on the remote host.
  Set `--remote-python` to its Python executable with NumPy. It needs absolute
  remote roots, a new local index and fresh output groups.
- `monitor watchdog` reads a trusted JSON file. Restart and termination on
  completion now require explicit `auto_restart` and
  `stop_controllers_when_all_complete` booleans. Check process selectors,
  restart commands and site limits before enabling either action.
