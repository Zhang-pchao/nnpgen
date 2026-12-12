# Data quality, provenance and train/test partitions

This guide applies to NNPGEN 0.5. For the original 0.4 commands,
see the [upgrade guide](upgrade-0.4.md). Existing `split-train-test` workflows
remain available. Use `partition` when you need frame-level evidence.

## Try it on four synthetic frames

Install the [release](../README.md#try-a-complete-data-workflow) with
the `lmdb` extra. In a fresh working directory run the following Bash commands.
Only the demo needs LMDB. The five dataset commands below require NumPy
(`dataset` extra), with ASE (`analysis` extra) for optional distance checks.

```bash
set -euo pipefail
nnpgen demo --output example
nnpgen dataset provenance --root example/source --output snapshot.json
nnpgen dataset verify-provenance --index snapshot.json --export-sources review.tsv
nnpgen dataset quality --index snapshot.json --output quality.json --fail-on warning

plan=(--index snapshot.json --output heldout --strategy group --test-ratio 0.5 --seed 7)
nnpgen dataset partition "${plan[@]}" --dry-run > preview.json
cat preview.json
```

Expect four frames, two groups and a feasible two-frame test set. Review
`frames_without_source`, `frames_without_group`, `groups_in_both_splits`,
`source_ids_in_both_splits` and the achieved fraction before continuing.
In the same shell, bind the write to the preview and check both sides.

```bash
mapping=$(python -c 'import json; print(json.load(open("preview.json"))["mapping_sha256"])')
nnpgen dataset partition "${plan[@]}" --expect-mapping "$mapping"
nnpgen dataset verify-partition --index snapshot.json --partition heldout --expect-mapping "$mapping"
nnpgen dataset quality --index heldout/test-index.json --against heldout/train-index.json \
  --output overlap.json --fail-on warning
```

Expect `verified: true` and a cross-check status of `PASS`. The example is
synthetic. The demo also keeps its own annotated index, split and LMDB round trip
inside `example/`. Use fresh paths for every output. The preview writes nothing
except the file created by your shell redirection.

## Prepare a real dataset

Point `--root` at one system or a tree of periodic, fixed-type Deep Potential
NPY systems. Each system needs `type.raw`, `type_map.raw` and one or more
`set.*` directories with `coord.npy`, `box.npy`, `energy.npy`, `force.npy`
and optionally `virial.npy`. Nonfinite data, inconsistent shapes, extra NPY
arrays, `nopbc` systems and external links in indexed inputs are rejected.
Keep datasets immutable throughout an operation. Keep indexes and reports outside
the dataset tree. Check units, atom order, label conventions and electronic
structure settings before pooling data. Quality reports assume eV, Å and eV/Å.
No unit conversion or inference is performed.

Use `--metadata method.json` to embed a JSON object describing units, labeling
method, software and protocol. Do not include credentials. Treat source paths,
annotations, mapping files and derived reports as potentially sensitive.

### Track the origin of a frame

VASP and ABACUS conversion writes a `sources.tsv` for the selected output frames.
It records relative paths and SHA-256 of the parsed bytes, including POSCAR or
the ABACUS atom-order mapping when used. The VASP reader selects the final
force block, requires a following TOTEN and checks the corresponding stress.
ABACUS requires single-point logs. Mapping discovery stops at the input root
or two parents above the log directory, whichever comes first. For symlinked
VASP inputs, set `--source-root` on conversion to a durable common parent.

```bash
nnpgen dataset provenance --root converted --output converted.json --metadata method.json
nnpgen dataset verify-provenance --index converted.json --source-root original-calculations
```

The optional upstream check needs the same relative layout as conversion.
It requires supported file references for every row. For separate calculation
roots, verify each conversion against its own root before combining them.
A file digest identifies a calculation file. It cannot identify which MD
trajectory supplied that calculation. Record that relationship explicitly.

For existing data, build an index, export a table with `verify-provenance
--export-sources review.tsv`, fill in known provenance and build a **new**
index with `--sources review.tsv`. Preserve converter file references in
`metadata`. An explicit table takes precedence, followed by a root
`sources.tsv`. Otherwise NNPGEN combines nested converter tables, resolving
each system relative to its table directory. With no table, source information
is unknown. If any table is used it must cover each frame exactly once.

A minimal annotated TSV for one system might contain these rows.

```text
system	set	frame	source_id	source_frame	group
.	set.000	0	run-A	120	parent-1
.	set.000	1	run-B	370	parent-2
```

| Column | Meaning |
| --- | --- |
| `system`, `set`, `frame` | Required relative system path (`.` for the root), set directory and zero-based row within the set |
| `source_id`, `source_frame` | Both known or both blank. Use a stable, globally distinct trajectory or file identifier and the original zero-based frame number |
| `group` | Shared isolation unit such as a parent structure, correlated trajectory family or sampling campaign |
| `metadata` | Optional JSON object per frame. Use a TSV-aware writer to quote JSON |
| `parent_frame_id` | Optional full frame ID from the immediate parent index, populated automatically on partition |

Use `verify-provenance --index snapshot.json --frame-id "$id"` with a full
frame ID from a finding or mapping to locate a frame. Use `--expect-id "$dataset_id"`
to enforce an independently saved identity. Keep trusted IDs and mapping
digests outside the files they protect. Checksums alone do not authenticate
a person or validate a source declaration.

### Read the quality report

`quality` computes energy per atom over frames and force norms over atoms,
separately by composition. It checks signed cell volume and numerical rank.
Supply project-specific `--max-force` and `--min-distance` only when justified.
Both thresholds are optional. Values within eight float64 ULPs of a threshold
are treated as equal. Distance checks use a periodic minimum image between
distinct atoms, skip invalid cells and singletons, and cost O(N²) per frame.
No frames are removed. Counts include all findings even if `--max-examples 0`
hides the examples. Atom and frame indices start at zero.

| Status in priority order | Meaning |
| --- | --- |
| `FAIL` | Invalid cell, mismatched labels on identical geometry, or cross-dataset overlap of exact geometry, declared group or exact source frame |
| `UNVERIFIED` | The cross-check lacks group or source-frame information on either side |
| `WARN` | Repeated geometry, threshold excursion or shared source ID across splits |
| `PASS` | No findings in the requested checks |

`--against` checks the primary frames against a reference. A match is counted
once per affected primary frame per check. Statistics and within-set checks
cover only the primary side. Check the training set separately. Review all
findings even when a higher-priority status is shown. Missing declarations
affect cross-check coverage even if there are zero observed overlaps.

The CLI writes the report before applying the exit policy. The default
`--fail-on error` exits nonzero for `FAIL`. Use `--fail-on warning` to
require `PASS` or `--fail-on never` to inspect findings without stopping a
pipeline. Invalid input and verification failures always stop the command.

### Choose a split that matches the evaluation

| Strategy | Kept together | Practical consideration |
| --- | --- | --- |
| `system` (default) | An entire system directory | A single system cannot be split this way |
| `group` | Every frame with the same declared group | Prefer for shared parent structures, replicas or multiple related trajectories |
| `source` | Every frame with the same source ID | Use trajectory IDs to hold out entire runs. Distinct DFT files may still share a trajectory |
| `block` | Each pair of source ID and `source_frame // block_size` | Requires `--block-size`. Adjacent blocks can remain correlated |
| `random` | Individual frames subject to the common constraints | Use only when frame-level randomization is justified |

All strategies link identical geometry and identical declared source-frame
pairs transitively. Other grouping constraints apply only to the chosen
strategy. Use a common group encompassing all required relationships when
multiple kinds of isolation are needed. Missing required fields or an
indivisible dataset cause an error. NNPGEN selects the closest attainable
nonempty global test count, using `--seed` for deterministic ordering.
It does not stratify chemistry or ensure training coverage of every element.
Review those distributions before training.

The output contains `train/`, `test/`, `train-index.json`, `test-index.json`,
`mapping.jsonl` and `report.json`. Child tables link back to parent frame IDs.
Arrays retain their numeric dtypes. NNPGEN stages both subsets, reads them back
and rechecks the parent before publishing the directory. `verify-partition`
recomputes assignments and checks both child indexes, frame links, mapping and
report. `--expect-mapping` pins actual assignments including the parent dataset ID.
Keep the original preview separately to record parameter choices.

### Go beyond exact duplicates

Review [distribution coverage](coverage.md) separately from leakage. For
stronger isolation, inspect [periodic nearest neighbors](similarity.md) and
[original frame lags](temporal.md). The optional partition flags
`--similarity-threshold` and `--guard-frames` connect all qualifying pairs
before splitting. These constraints are verified on replay. Keep the analysis
extra available for structural checks. A [training record](training-records.md)
can bind the resulting split to a specific model, configuration and reports.

## Interpret identity and scope

- `dataset_id` covers relative layout, raw hashes of type and supported NPY
  files, selected source tables, annotations and frame records. Unrelated logs
  and files are outside this scope. `index_sha256` covers the serialized index.
  Move the index, data and referenced tables together, preserving relative paths.
- `frame_id` identifies an annotated occurrence. Pair it with `dataset_id`.
  Exact geometry fingerprints normalize atom order, local type indices, signed
  zero and supported numeric values. Force vectors follow their atoms. Labels
  include energy, forces and any virial. Floating values wider than 64 bits and
  integers outside ±2^53 are rejected.
- Loading an index rereads its inputs. Arrays are memory mapped, while frame
  records and the JSON index use memory proportional to the number of frames.
  Budget disk space for both output subsets, their indexes and the mapping.
- Exact equality misses near duplicates, periodic translations and rotations.
  Passing these checks cannot establish temporal independence, representative
  sampling, physical accuracy or the validity of a trained potential.
