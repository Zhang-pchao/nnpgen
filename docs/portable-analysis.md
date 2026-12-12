# Portable analysis and force-only data

## Paired LAMMPS timing reports

`nnpgen train paired-benchmark --manifest timing.json --output reports/timing`
reads existing logs; it neither launches simulations nor infers acceptance.
Paths below are relative to the manifest, not the shell working directory.

```json
{
  "baseline": "reference",
  "candidate": "candidate",
  "timestep_fs": 0.5,
  "protocol": {"description": "Same allocation, alternating order, common initial state"},
  "runs": [
    {"pair": "1", "model": "reference", "log": "reference/log.lammps", "loop_index": 1},
    {"pair": "1", "model": "candidate", "log": "candidate/log.lammps", "loop_index": 1}
  ]
}
```

`loop_index` is zero-based and explicit: a warmup followed by timing usually
uses index 1. Failed logs, zero-step loops, duplicate arms, reused log paths,
and incomplete or mismatched pairs are rejected. All pairs in a report must
agree on step, atom and process counts. Use separate manifests for different
workloads. The parser accepts MPI timing tables with or without a CPU column. The report records log and
manifest SHA-256 values, ms/step, ns/day, mean MPI timing sections, median and
range, paired ratios, and the ratio of medians. It does not validate a protocol
merely because the manifest declares it. Model parity, GPU/CV backends, initial
state, temperature stability and scientific qualification require independent
records. No confidence interval is inferred from a few short runs.

## Force-only records

Existing project callers can use:

```python
from nnpgen.dataset.lmdb import write_force_lmdb
report = write_force_lmdb(frames, output, type_map, nframes, natoms)
```

Each frame is exactly `atom_types: (N,)` (zero-based integers),
`coords: (N,3)` (angstrom), `cells: (3,3)` (angstrom),
`forces: (N,3)` (eV/angstrom), and `atom_pref: (N,1)` (positive linear weights).
Composition is fixed within one LMDB. Energy and virial placeholders are
forbidden. All frames are validated before atomic installation; existing
outputs are refused. The `label_policy=force-matching` metadata distinguishes
this schema from ordinary energy/force records. The downstream loader and loss
must independently support force-only records and the weight convention.

The CLI accepts one canonical frame per NPZ and a checksummed manifest:

```json
{
  "type_map": ["C", "N"],
  "natoms": 2,
  "records": [
    {"path": "records/point-001.npz", "sha256": "REPLACE_WITH_SHA256"}
  ]
}
```

```bash
nnpgen dataset force-records-to-lmdb --manifest forces.json --output data/train.lmdb
nnpgen dataset validate-lmdb --input data/train.lmdb --full
```

The manifest is retained as dataset provenance. The library does not decide
centroid selection, teacher identity, masses, sampling duration, block counts,
split membership or convergence. A case adapter must validate those before
exporting canonical records. Existing energy/force NPY-to-LMDB commands are
unchanged.

## Water structural diagnostics

Use a fresh output directory and a water-containing NPY system. Update the
oxygen and hydrogen indices and geometric criteria for your own data.

```bash
nnpgen analysis water-extract --path data/system --output features/system.npz \
  --source-id sample-a --group control --oxygen-type 0 --hydrogen-type 1 \
  --oo-cutoff 3.5 --angle-cutoff-deg 150
printf 'group\tfeature_path\ncontrol\tsystem.npz\n' > features/tasks.tsv
nnpgen analysis water-compare --tasks features/tasks.tsv --output reports/structure
```

The TSV header is `group<TAB>feature_path`; feature paths resolve relative to
the TSV. Any nonempty group name is accepted. Install `.[analysis]` for extraction
and add `.[plot]` and `--plot` for optional comparison figures. Triclinic cells
use ASE's minimum-image algorithm. Extracted sidecars record cutoff definitions;
known conflicting definitions are refused during aggregation. Legacy features
without sidecars lack this evidence and must be checked separately.

These are water-specific geometric ownership and hydrogen-bond metrics. They
do not assign electronic charges or establish ensemble or thermodynamic
convergence. Groups must have internally consistent oxygen counts. Reports
pool frames, so correlated trajectories and unequal sampling are not given
statistical independence by aggregation.

## Migration from earlier development snapshots

- Dataset splits default to local input and refuse existing targets. Remote
  fetch requires `--sync-source --remote-host HOST --remote-root PATH`;
  `--clean-target` explicitly authorizes replacement. Source/output overlap is
  rejected. RAW outputs include all selected `set.*` arrays. Sets with fewer
  than two frames are rejected rather than creating empty train/test arrays.
- Geometry builders derive LAMMPS types from sorted present elements. Pass
  `--type-map H,O,N,Na,Cl,Ti,C,Si` to reproduce the historical eight-type map.
  Always record the type map used by the target potential.
- Generic RNG defaults are zero. Pass the historical seed explicitly when
  reproducing an old generated structure or split.
- Geometry uses ASE >= 3.23, which supports LAMMPS mass export; junction
  registration also requires SciPy. Optional dependencies stay outside the
  minimal base installation.
- `water-compare` generates data/report files by default; plots are opt-in.

## Scheduler portability

The legacy controller accepts neutral host aliases `--pbs-host`, `--slurm-host`
and `--slurm-alt-host` plus corresponding `--*-run-root` options. Numbered
option names remain compatibility aliases and stored legacy keys remain
readable; they do not select a real host. Slurm partition/core mappings and
walltime must be explicit. PBS submission requires a `--pbs-policy` JSON file:

```json
{
  "nodes": {
    "compute-a": {"queue": "batch", "cores": 8},
    "compute-b": {"queue": "batch", "cores": 16}
  },
  "queue_order": ["batch"],
  "reserve": {"batch": 1},
  "avoid_nodes": []
}
```

This controller still consumes the `pestat` table format with its task-count
column; it is not a discovery adapter for every PBS installation. Unknown task
counts and unlisted nodes are not eligible. Verify the supplied policy against
live site rules. Offline tests exercise parsing and selection only; this release
does not qualify any live scheduler submission route.

Preparation commands now require explicit queue, node expression, walltime,
and relevant core counts instead of fabricating a historical site allocation.
Missing planning templates leave resource fields unknown. The local examples
and regression tests run offline. The command `dft convert-dataset` writes
files and runs Python on the remote host over SSH. Its optional
`--cleanup-large` deletes remote files. Review the targets before enabling it.

## ABACUS conversion scope

The parser supports one single-point result per log with Cartesian coordinates
whose header declares `UNIT = <value> Bohr`; coordinates and lattice vectors
in the same lattice-constant unit are converted to angstrom. Forces must be
reported in eV/Angstrom and final energy in eV. Concatenated and multi-step logs
are refused to avoid mixing an earlier convergence marker with later labels.
Other ABACUS output variants require a separately validated parser adapter.

`compare-labels` currently accepts one selected NPY set per dataset and rejects
multiple sets explicitly. The comparison is index-wise. Shared coordinates and cells must
match within `--geometry-atol` (default 1e-6 Å). No periodic wrapping, alignment
or permutation is applied. Use `--require-geometry` to reject missing geometry.
Check `alignment.unverified` and independently verify units and frame identities.
