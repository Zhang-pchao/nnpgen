# NNPGEN

Prepare and audit datasets for machine learning potentials. Trace a frame to its
source, check a train/test split for overlap and connect a model to a verified
dataset. The offline examples use synthetic inputs and need no GPU or scheduler.

[Release 0.5.1](https://github.com/Zhang-pchao/nnpgen/releases/tag/v0.5.1) ·
[Installation](#choose-an-installation) · [Codex Skill](#use-with-codex) ·
[Workflows](docs/workflows.md) · [Changelog](CHANGELOG.md)

## Try a complete data workflow

Use Python 3.9 or later in a fresh directory. These Bash commands install the
release wheel with the extras used below. Check your active interpreter with
`python -m nnpgen doctor --json` if the console command is missing.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'nnpgen[lmdb,analysis] @ https://github.com/Zhang-pchao/nnpgen/releases/download/v0.5.1/nnpgen-0.5.1-py3-none-any.whl'
nnpgen --version
nnpgen doctor --require lmdb --require analysis
nnpgen demo --output example
```

Expect a verified two-frame train and two-frame test split and an exact NPY
to LMDB round trip. Two diagnostics are intentional. The held-out composition
is absent from training (`WARN`), and two observations cannot support a lag-one
correlation estimate (`UNVERIFIED`). Omit `--output` for a disposable demo.
A saved demo needs a new directory.

```bash
nnpgen dataset verify-partition --index example/index.json --partition example/partition
nnpgen dataset quality --index example/partition/test-index.json \
  --against example/partition/train-index.json --fail-on warning
nnpgen dataset similarity --index example/index.json --match-examples --select 1
```

## Start with your own data

For periodic, fixed-type Deep Potential NPY data, replace `data` with a system
or a dataset root. Run the checks in a separate working directory. Keep inputs
immutable and choose fresh paths for indexes, reports and partitions.

```bash
nnpgen dataset inspect --root data
nnpgen dataset provenance --root data --output index.json
nnpgen dataset quality --index index.json --output quality.json
```

Review flagged frames before training. A passing overlap check cannot establish
statistical independence. Use development data to calibrate cutoffs and keep
the final test set sealed during model selection.

| Task | Guide |
| --- | --- |
| Trace labeled frames, inspect quality and reproduce a split | [Data integrity](docs/data-integrity.md) |
| Compare environments and select diverse frames | [Structural similarity](docs/similarity.md) |
| Check trajectory lags and split boundaries | [Temporal checks](docs/temporal.md) |
| Compare compositions and observable distributions | [Coverage](docs/coverage.md) |
| Convert train and validation sets, evaluate or plot results | [NPY, LMDB and DeePMD](docs/workflows.md#npy-and-lmdb) |
| Bind a model to its inputs and reports | [Training records](docs/training-records.md) |
| Configure a site, archive DFT results or recover a manifest | [Remote operations](docs/workflows.md#remote-operations) |
| Compare LAMMPS timings, force-only data or water structure | [Analysis](docs/portable-analysis.md) |
| Build a silica interface | [Silica junction API](README_sio2_junction.md) |

## Use with Codex

The repository includes a [small NNPGEN Skill](.agents/skills/nnpgen/SKILL.md).
Codex can discover it from this checkout. To use it in other projects, ask Codex
to install this version in your user skills directory.

```text
Use $skill-installer to install https://github.com/Zhang-pchao/nnpgen/tree/v0.5.1/.agents/skills/nnpgen
```

On your next turn, try the following request.

```text
Use $nnpgen to check my Python environment, inspect data/ and preview a train/test split. Leave the input files unchanged.
```

The Skill provides instructions for Codex. Install the Python package separately
on the machine running the commands. The CLI also works without Codex.

## Choose an installation

From a checkout run `python -m pip install .` for the base CLI. To install a
capability, use `python -m pip install '.[lmdb]'` or combine extras such as
`'.[analysis,plot]'`. With the release URL above, change the extra inside
`nnpgen[...]`. For offline installation, use the
[wheelhouse instructions](docs/workflows.md#offline-installation).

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

## Command reference and development

Run `nnpgen --help`, then `nnpgen dataset --help` or the equivalent for
`md`, `dft`, `geo`, `train`, `analysis` and `monitor`. Use the command's
`--help` to check what it writes. Submission commands can start jobs.
Some previews contact remote hosts or create reports and prepared inputs.

See [site configuration and workflows](docs/workflows.md),
[upgrading from 0.3](docs/upgrade-0.4.md) and [contributing](CONTRIBUTING.md).
