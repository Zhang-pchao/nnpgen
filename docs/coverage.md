# Check coverage before evaluating a model

Use `nnpgen dataset coverage` to inspect a periodic DP NPY dataset or to ask
which test frames fall outside the observed training distributions. It needs
the `dataset` extra (NumPy). First [build verified frame indexes](data-integrity.md).
Place each new report outside both dataset roots. The command rechecks input
identities and never removes or reassigns frames.

## Compare test data with training data

After the [offline demo](data-integrity.md#try-it-on-four-synthetic-frames),
run these commands in the directory containing `example/`.

```bash
nnpgen dataset coverage --index example/index.json --output overview.json
nnpgen dataset coverage --index example/partition/test-index.json \
  --against example/partition/train-index.json --output comparison.json
```

The demo holds out a whole composition. Expect a warning about an unseen
composition even though the split can pass the independent overlap check.
For real evaluations, put the **candidate** in `--index` and the **reference**
in `--against`. Reversing these arguments changes the question.

- Start with `index.elements` and `against.elements`. Each element or type name
  has counts of frames containing it and atoms summed over those frames.
  Unused entries in a type map are excluded.
- Divide each `frames_by_source` count by `frames` to get its contribution.
  Repeated observations count each time. Unknown origins contribute to
  `frames_without_source`. A declared source can represent a file or
  a trajectory. Review source IDs before sharing reports.
- Inspect `compositions` for **exact** type counts. Use `composition_key` to
  distinguish names containing digits. A missing side is `null`. Only shared
  compositions have a numerical comparison. A composition present solely
  in the training reference is listed without raising a warning.

## Understand the measurements

Each frame has weight one within its composition. Quantiles use linear
interpolation over the sorted values. The report gives the minimum, 5th
percentile, median, 95th percentile and maximum.

| Metric | One observation per frame |
| --- | --- |
| `energy_per_atom_eV` | Total energy divided by atom count |
| `max_force_eV_per_A` | Largest atomic force vector norm |
| `rms_force_eV_per_A` | Square root of the mean squared atomic force vector norm |
| `volume_per_atom_A3` | Positive cell determinant divided by atom count |
| `number_density_atoms_per_A3` | Atom count divided by cell volume |

For each shared composition, `comparison.metrics` counts primary observations
below and above the reference extrema. Equality includes eight float64 ULPs
of each boundary. `wasserstein_1` integrates the absolute gap between the two
empirical cumulative distributions. It uses the same units as its metric,
allows unequal frame counts and is zero for identical empirical distributions.
A nonzero distance alone never triggers a warning. For example, translating
every per-atom energy by 0.1 eV shifts that distribution by 0.1 eV per atom.

Use the same units, labeling conventions, energy reference and comparable
methods before interpreting a shift. Coverage assumes eV and angstrom without
conversion. Invalid cells stop the command. A range excursion can come from
a small reference sample. Matching scalar distributions cannot establish
structural coverage, temporal independence or model accuracy.

## Locate flagged frames

`findings` counts affected primary frames separately for unseen elements,
unseen compositions and excursions outside reference ranges. These categories
can overlap. Frames outside several scalar ranges count once in
`outside_reference_range`. Unseen compositions have no numerical baseline.
Set `--max-examples` to cap examples per finding or source gap (default 5,
zero keeps counts only). Each example includes the relative system, set,
zero-based frame and full frame ID. Look up the first unseen composition in the demo.

```bash
id=$(python -c 'import json
with open("comparison.json") as stream:
    examples = json.load(stream)["findings"]["unseen_composition"]["examples"]
print(examples[0]["location"]["frame_id"])')
nnpgen dataset verify-provenance --index example/partition/test-index.json --frame-id "$id"
```

For a missing-source example on the reference side, use the reference index.

`WARN` marks unseen elements, unseen compositions or range excursions.
Otherwise, missing source declarations give `UNVERIFIED` and complete
declarations give `PASS` for the requested checks. Without `--against` only
the primary overview and source completeness are assessed. The default
`--fail-on never` reports findings without stopping a pipeline. Use
`--fail-on warning` to exit nonzero after writing any non-PASS report.
Invalid inputs, verification failures and output collisions always fail.
