# Screen structural neighbors and plan a protected split

Screen periodic fixed-type DP NPY data after [creating a verified index](data-integrity.md).
Install `nnpgen[analysis]` for NumPy, SciPy and ASE. Use matching units, element names
and cell conventions. Compare the test index against the training index for a
held-out assessment. Keep a final test set sealed during development.

## Try a small example

After running `nnpgen demo --output example` with the `lmdb,analysis` extras,
inspect the two nearest-neighbor pairs within the full synthetic dataset.

```bash
nnpgen dataset similarity --index example/index.json --match-examples \
  --all-neighbors --select 1 --output neighbors.json
nnpgen dataset partition --index example/index.json --output proposed \
  --strategy group --guard-frames 1 --similarity-threshold 0.001 --dry-run
```

The demo contains two frames per composition related by translation. Both
frames can identify the other as a neighbor. The illustrative cutoff is for
this synthetic test alone. The command only previews the split. Remove
`--dry-run` and pass the preview's `--expect-mapping` digest after review.

## Review the nearest frames

```bash
nnpgen dataset similarity --index split/test-index.json \
  --against split/train-index.json --match-examples --output test-screen.json
```

Without `--against` the nearest-neighbor search excludes only the query row.
Different frames with the same coordinates remain eligible. Comparisons require
matching element names and counts. The search uses an exact Euclidean KD tree
on the chosen features. The report summarizes each query's nearest distance by
composition. `--all-neighbors` includes one nearest peer per comparable query.
Ties can return any nearest peer. `exact_geometry` refers to the displayed pair.
Use `dataset quality` separately to find all exact overlaps and label conflicts.

- The **local** descriptor collects each atom's first `--neighbors` distances
  (default 4) to each neighbor species, up to the available number of distinct
  sites. For each central species, neighbor species and rank, sort those
  distances over the central atoms and average consecutive slices into at
  most `--bins` bins (default 8). Slice boundaries are equally spaced integer
  indices rounded down. Correlations between ranks are lost in pooling.
- `--descriptor pair` retains all sorted distances between distinct sites
  separately for each unordered species pair. It uses quadratic storage per frame.
- Both include the three sorted cell edge lengths and cube root of the volume
  per atom. Distances use the periodic minimum image, including triclinic cells.
  Geometry features use angstroms. They do not include labels. Each feature
  has equal weight in the root mean square difference. Local environments are
  summarized at frame level. A rare site can be masked by averaging.

**Descriptor distance and positional RMS displacement measure different things.**
The screen can recognize reordered or translated structures but also match
unrelated arrangements with similar distance distributions. Cell basis changes
and floating-point rounding can change the score. A score of zero does not
prove structural identity. Examine candidates before making sampling decisions.

Use `--match-examples` to compare atomic sites for up to `--max-examples`
closest primary frames per composition (default 5). For identical cells this
uses minimum-image, minimum-squared-distance assignment within species. It
tries zero translation and shifts that align one anchor of the rarest species
to each corresponding reference site. The best trial receives one translation
refinement. The reported RMS is a feasible upper bound. The maximum displacement
uses the same assignment. There is no rotation fit or guarantee of a globally
optimal translation. This check can return `UNVERIFIED` for different cells,
more than 1,024 atoms of one species or more than 8,388,608 assignment costs
over all trials. It does not alter distances, thresholds or split constraints.

## Set an explicit screening policy

Start without a threshold. Review known related and unrelated pairs for the
same descriptor, settings and composition before choosing `--threshold`.
The count is affected **primary frames**, including exact repeats, with nearest
distance at or below the threshold. Pairs may appear in both directions. The
fraction uses only comparable primary frames.

| Status | Interpretation |
| --- | --- |
| `WARN` | At least one candidate lies within the cutoff |
| `UNVERIFIED` | No flagged candidate but at least one query lacks a peer |
| `DESCRIPTIVE` | All queries have peers and no cutoff was specified |
| `PASS` | All queries have peers and their scores exceed the supplied cutoff |

Check `without_peer` even on warnings. The default `--fail-on never` prints
findings. Use `--fail-on warning` to require a screening PASS. Optional site
matches have their own status. Invalid or modified inputs always stop processing.

## Choose candidates and prevent overlap

Use `--select N` on an indexed development pool. The result contains frame IDs for review.
Selection is deterministic for fixed inputs and returns at most N frames per
composition. With a reference it starts from each query's distance to the
reference. Without a reference for that composition it starts at the frame
closest to the descriptor centroid. Each subsequent step picks the frame
farthest from the reference and selected frames combined. Selection stops once
all remaining distances are zero. No arrays are copied and no frames removed.
A large score can also indicate malformed data. Check quality before promotion.

The following optional constraints work with all partition strategies.

- `--similarity-threshold` links **all** same-composition pairs within the
  specified feature distance, not just each frame's nearest match. Use the
  same `--descriptor`, `--neighbors` and `--bins` as the reviewed screen.
- `--guard-frames` links frames from the same source with an inclusive gap
  in original source-frame numbers. Every frame needs provenance. See
  [temporal checks](temporal.md) for choosing and reviewing lags.
- Both constraints apply transitively with the existing geometry, source-frame
  and strategy constraints. A dense trajectory can become indivisible. The
  command never drops buffer frames to manufacture a feasible split.
  `verify-partition` regenerates these links using the saved parameters.

Building features takes quadratic pair work per frame. Local distance
temporaries are blocked. Feature matrices and search trees reside in memory.
Dense radius searches can approach quadratic work in the number of frames.
Use small probes before applying pair fingerprints or broad radii to large systems.
