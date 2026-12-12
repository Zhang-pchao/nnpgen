# NNPGEN

NNPGEN is a Python toolkit for preparing and auditing datasets for machine
learning potentials. Trace frames to their sources, check for overlap between
training and test sets and verify which inputs belong to a model.

[Release 0.5.2](https://github.com/Zhang-pchao/nnpgen/releases/tag/v0.5.2) ·
[Installation](#choose-an-installation) · [Codex Skill](#use-with-codex) ·
[Workflows](docs/workflows.md) · [Changelog](CHANGELOG.md) · [MIT](LICENSE)

## Try a complete data workflow

Use Python 3.9+ in a new directory. After installation this four-frame example
runs offline on a CPU. No model, GPU or scheduler is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'nnpgen[lmdb,analysis] @ https://github.com/Zhang-pchao/nnpgen/releases/download/v0.5.2/nnpgen-0.5.2-py3-none-any.whl'
nnpgen --version
nnpgen doctor --require lmdb --require analysis
nnpgen demo --output example
```

Expect `PASS`, two train frames, two test frames and zero differences after
an NPY to LMDB round trip. The held-out composition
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

## Choose an installation

From a checkout, run `python -m pip install .` for the base CLI or
`python -m pip install '.[dataset]'` for NPY work. See the
[optional dependencies](docs/workflows.md#installation-options) and
[offline installation](docs/workflows.md#offline-installation) guides.
Run `python -m nnpgen --help` if the console command is missing.

## Use with Codex

The optional [Skill](.agents/skills/nnpgen/SKILL.md) works in this checkout.
For other projects ask Codex to install it. Install Python dependencies
separately on the machine running NNPGEN.

```text
Use $skill-installer to install https://github.com/Zhang-pchao/nnpgen/tree/v0.5.2/.agents/skills/nnpgen
```

Then try `Use $nnpgen to inspect data/ and preview a split without changing inputs.`

## Development and license

Use `main` for releases and `devel` for integration. Read the
[contribution guide](CONTRIBUTING.md) and [upgrade notes](docs/upgrade-0.4.md).

The [MIT License](LICENSE) permits use, modification and redistribution,
including commercial use. Keep the copyright and permission notices in all
copies or substantial portions of the software.
