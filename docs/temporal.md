# Check trajectory correlations and split boundaries

Use the NumPy-based `dataset temporal` command to check two questions before
training. Do energy and force statistics vary together at selected frame lags?
How close are training and test frames from the same trajectory?

## Run a check

Install the `dataset` extra. Follow the [provenance and partition guide](data-integrity.md)
to create a verified parent index and a train/test partition. Each source ID
should identify one trajectory with a consistent frame numbering convention.
Supply original, zero-based frame numbers in `sources.tsv`. Use distinct IDs
for independent runs, including restarts whose frame numbers reset.

```bash
nnpgen dataset temporal --index snapshot.json --lags 1 5 10 --output series.json
nnpgen dataset temporal --index heldout/test-index.json --against heldout/train-index.json \
  --lags 5 10 --guard-frames 5 --output boundary.json --fail-on never
```

For the four-frame demo, expect `UNVERIFIED` because the series are too
short to estimate correlations. Read `cross.status` separately for the guard.
The numbers above are examples. Choose lags and a guard based on your sampling
protocol. File order, set numbers, paths, groups and frame IDs carry no time
information. A separate DFT file ID per frame cannot reconstruct a trajectory.
Use a fresh report path outside both dataset roots. The command rechecks both
indexes and leaves the data unchanged.

## Read the correlations

`series` describes the primary index, separately for each declared `source_id`.
For each positive lag *k*, use only observed pairs at *t* and *t + k* on the
original frame grid. At lag 2, the samples 0, 2, 6, 8 give two pairs
(0, 2) and (6, 8). A missing intermediate sample never shortens a lag. The
default lag is 1. No physical time interval is inferred.

Each `series[].lags[]` entry gives `pairs` and two lagged Pearson correlations.
For each scalar, the leading and trailing samples are centered separately over
those pairs, then their centered dot product is divided by the product of their
Euclidean norms. The input scalars are total energy divided by atom count
(`energy_per_atom`) and the largest Euclidean force norm among atoms
(`max_force_norm`). Check labeling methods and units before pooling systems.

All rows at a repeated source timestamp are excluded from correlations.
`provenance_coverage` reports missing rows, ambiguous timestamps and affected
frames on each side. Undefined estimates are JSON `null` with reasons in
`undefined`. This covers fewer than two pairs, a constant endpoint vector, and
a source ID spanning multiple compositions. Counts still show available time
pairs. Even a low correlation in both observables cannot establish frame
independence or justify a universal decorrelation time.

## Read the boundary check

With `--against`, `cross` compares only equal source IDs. The guard is an
inclusive absolute difference in original frame numbers. It defaults to zero
and requires `--against` when specified. The comparison uses sorted searches
and does not allocate a dense timeline or a frame-by-frame matrix.

- `minimum_lag` is the closest observed difference, including outside the guard.
  It is null if no known source IDs overlap.
- `pairs_within_guard` counts every matching row pair. Two copies on one side
  and three on the other at the same timestamp contribute six `exact_pairs`.
- `index_frames_within_guard` and `against_frames_within_guard` count distinct
  affected rows per side. Examples give a nearest reference for each shown
  primary row. `--max-examples 0` hides witnesses and retains counts.

`cross.status` is FAIL on any observed guard violation, UNVERIFIED on missing
source coordinates if no violation is observed, and PASS otherwise. Repeated
timestamps remain comparable for the guard. The overall report also considers
correlation support and ambiguity.

| Overall status in priority order | Meaning |
| --- | --- |
| FAIL | At least one known pair lies within the guard |
| UNVERIFIED | Missing source coordinates, ambiguous timestamps or an undefined correlation |
| WARN | Exactly two usable pairs for a lag, forcing absolute correlation to one |
| PASS | All requested checks have support and no observed guard violations |

The CLI emits the report before applying its exit policy. The default
`--fail-on error` stops on FAIL. Use `--fail-on warning` to require PASS, or
`--fail-on never` to review findings without stopping a pipeline. Invalid
inputs and stale indexes always stop the command. A guard violation is a
reason to review the split, for example by holding out entire trajectories
with `partition --strategy source`. This diagnostic never moves or removes frames.
