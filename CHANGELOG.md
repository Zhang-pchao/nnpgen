# Changelog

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
