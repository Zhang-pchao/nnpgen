# Changelog

## 0.5.2 — 2026-12-13

- Clarify [installation and MIT reuse](README.md) and verify that installed
  wheels include the full repository copyright and permission notice.
- Keep named DFT controller paths separate. Respect configured smoke and run
  paths when preparing a plan. Review [existing job paths](docs/workflows.md#planning-and-controller-paths)
  before resuming a custom job created with an older release.
- Check the host and frame count for single-host conversions. Use the archive
  workflow for dual Slurm runs. The revised example checks the current
  conversion report before validating the installed dataset.

## 0.5.1 — 2026-12-12

This maintenance release keeps the existing commands, scientific criteria and
report formats. Check exit codes in scripts that automate archive or recovery.

- Start with the [quick start](README.md#try-a-complete-data-workflow) or
  [Codex Skill](README.md#use-with-codex). The [workflow guide](docs/workflows.md)
  covers offline installation, conversion, evaluation and remote operations.
- Recheck dataset inputs and report destinations for quality, similarity,
  coverage and temporal audits. Avoid serializing command reports twice and
  point missing similarity dependencies to the analysis extra.
- Respect explicit DFT target names and use the primary template for single-host
  Slurm. A failed scheduler query no longer looks like an empty queue. Recovery
  with unresolved jobs refuses to apply changes. Failed archive conversions
  retain their report and return a nonzero exit status.
- Check model readability and protect existing outputs before submitting
  built-in MACE jobs. Preparation and dry runs still work without a model.

## 0.5.0 — 2026-12-12

### Structure, coverage and training records

- Screen periodic structures by local environments or pair distances, inspect
  candidate site matches and select diverse frames. Use optional structural
  and temporal guards when partitioning. See [similarity](docs/similarity.md).
- Compare [distribution coverage](docs/coverage.md) by exact composition
  and diagnose [trajectory correlations](docs/temporal.md) at original lags.
- Bind single-file checkpoints and training configurations to verified
  partitions and optional reports with [training records](docs/training-records.md).
- Show the expected coverage warning and insufficient correlation support in
  the offline demo. The analysis extra now explicitly includes SciPy.

### Data integrity and splitting

See the [data integrity guide](docs/data-integrity.md) for a reproducible example.

- Index periodic fixed-type DP NPY inputs with per-file and per-frame hashes.
  Verify raw calculations, look up frame origins and export editable source tables.
- Record the selected VASP and ABACUS inputs in `sources.tsv`. Require a final
  VASP energy and stress associated with the chosen force block. Restrict ABACUS
  mapping discovery to the declared input tree.
- Audit composition statistics, cells, duplicate structures, conflicting labels,
  optional force and distance thresholds, and cross-dataset overlap.
- Add system, group, source, block and random partitions with common duplicate
  constraints, deterministic previews, reversible mappings and independent
  verification. Retain the existing `split-train-test` command.
- Extend the offline demo and clean-wheel checks through partition verification.

## 0.4.0 — 2026-12-12

Read the [upgrade guide](docs/upgrade-0.4.md) before changing an existing workflow.

### Installation and first use

- Add `--version`, offline `doctor` checks, and an end-to-end synthetic `demo`.
- Make command help available without numerical extras. Test base and LMDB
  wheel installations from outside the source tree. Use one version source.
- Apply project settings before constructing command defaults and reject unknown keys.

### Data and evaluation

- Add relocatable manifests, atom type checksums, stricter NPY and LMDB validation,
  explicit prefix comparison and staged force-only provenance.
- Plan splits without writes, retain backups on replacement, accept arbitrary system
  names in fine-tuning input generation and check for shared train/validation systems.
- Validate complete ordered compositions for VASP, use the bundled PBS converter
  and omit missing energy labels in EXTXYZ.
- Check geometry for label comparisons and handle both MPI timing column layouts.
  Keep rejected prediction batches out of saved evaluation arrays.

### Defaults and migration

- Require fresh outputs for affected conversion, reporting and prediction paths.
  Remove fixed element lists and site-specific scheduler or Conda choices.
- Correct MD command routing. Preserve structures and trajectories by default.
  Make watchdog restart and stop behavior opt-in.

## 0.3.0 — 2026-12-02

### Added

- Portable paired LAMMPS timing reports with explicit timed-loop selection,
  complete-pair validation, input hashes, throughput statistics and timing sections.
- Force-only LMDB writer and full validator, plus a checksummed canonical NPZ
  import command. Energy/virial placeholders are rejected.
- Water structure extraction and arbitrary-group comparison with triclinic
  minimum images, explicit type selection and optional plots.
- Convergence-filtered ABACUS single-point conversion, source atom-order
  restoration, and label comparison with raw and offset-removed energy errors.
- Silica junction and nanodroplet builders recovered from development sources.
- Python 3.9/3.12 CI, release instructions and portability/migration documentation.

### Changed

- Consolidated uncommitted utilities into the maintained source tree.
- Dataset splitting now defaults to local sources and refuses existing output;
  remote synchronization and cleanup require explicit flags. RAW output includes
  all selected sets and split seeds use relative identities instead of host paths.
- Removed embedded cluster node, queue, reserve, core and long-walltime policies;
  PBS controller policy and scheduler resources must be supplied explicitly.
- Geometry type order is derived from present elements or `--type-map`; random
  seeds default to zero. Pass historical maps/seeds for exact reproduction.
- Require ASE >= 3.23 for supported mass export and declare geometry/analysis
  dependencies separately from the minimal installation.
- Aligned package and runtime version strings at 0.3.0.

### Correctness and scope

- Convert declared ABACUS length units and reject multi-step/concatenated logs.
- Reject non-finite labels, malformed force-only weights, duplicate inputs,
  failed timings, unsafe split path overlap and unsupported multi-set comparisons.
- Scientific acceptance, model runtime qualification and production scheduling
  remain the responsibility of the consuming project.
