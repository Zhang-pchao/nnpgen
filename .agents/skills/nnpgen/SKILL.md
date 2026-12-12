---
name: nnpgen
description: Install or use NNPGEN to inspect neural network potential datasets, check provenance and train/test overlap, prepare a reproducible split, convert DP NPY to LMDB, or verify a training record.
---

# NNPGEN

Use the selected host and Python environment. Check `python -m nnpgen --version`
and `python -m nnpgen doctor --json`. Consult the installed command's `--help`
for exact flags. If installation is needed, use a fresh environment and the
[release instructions](https://github.com/Zhang-pchao/nnpgen#choose-an-installation).
Use `dataset` for NumPy checks, `lmdb` for conversion or the offline demo, and
`analysis` for structural screening. Run `python -m nnpgen demo` without an
output directory for a disposable self-test.

## Choose the requested operation

Prefix commands below with `python -m nnpgen`. Replace uppercase placeholders
with actual paths or the preview's `mapping_sha256` value (SHA).

- Start with `dataset inspect --root DATA`. For a read-only review, print to
  stdout and use existing indexes or a temporary directory outside the inputs.
- For periodic fixed-type DP NPY, run `dataset provenance --root DATA --output INDEX`
  and `dataset verify-provenance --index INDEX`. Preserve source tables and
  original frame numbers. Never invent trajectory IDs from file order.
- Run `dataset quality --index TRAIN` and
  `dataset quality --index TEST --against TRAIN`. Here TRAIN and TEST are
  index files. Compare coverage, temporal proximity or similarity in the same
  direction when relevant. Report missing provenance as unverified.
- Preview `dataset partition --index INDEX --output NEW --strategy group --dry-run`
  only when groups are declared. Otherwise choose an appropriate system or
  source split. Preserve the requested strategy. On an authorized write, pin
  the mapping by replacing `--dry-run` with `--expect-mapping SHA`. Then run
  `dataset verify-partition --index INDEX --partition NEW --expect-mapping SHA`.
- For LMDB, build a manifest per split, use a consistent type map, then run
  `dataset validate-lmdb --input DB --full` and
  `dataset compare-npy-lmdb --manifest TSV --lmdb DB`.
- See `train record --help` to bind existing artifacts. Run
  `train verify-record --record RECORD` to check them. Checksum agreement
  alone does not prove that training ran.

Keep inputs immutable and reports outside dataset roots. Flag suspicious frames
by ID for review. Avoid inferring independence from a passing overlap check or
duplicates from a descriptor score alone. Only submit, recover or replace jobs
when explicitly requested. A dry run can still contact a host or write files.
