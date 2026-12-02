# Development and portability contract

Maintain two long-lived branches: `main` for tested releases and `devel` for
integration. Short feature branches are optional; remove them after integration
and after preserving any uncommitted work. Worktree removal must not break
active jobs, editable installations, or retained reproduction records.

## Module ownership

- `dataset`: structure/label conversion, schemas, splits, checksums and validation.
- `train`: portable training input preparation, evaluation and timing reports.
- `analysis`: reusable structural diagnostics with explicit selection semantics.
- `geo`: optional chemistry-specific builders; their names and documentation
  must describe the chemical assumptions. They are not universal chemistry APIs.
- `md`, `dft`, `monitor`: configurable orchestration and scheduler adapters.

Reusable code takes paths, type maps, thresholds, group names, and protocol
choices as arguments or configuration. Never embed project model names,
checkpoints, dataset cardinalities, scheduler IDs, host aliases, credentials,
or claims about a particular experiment. Keep scientific constants and format
constants distinct from configurable protocol choices.

A project owns its scientific sampling contract, force definition, teacher
lineage, acceptance thresholds, runtime environment and scheduler resources.
Do not copy an entire production script into this library. Extract a small API,
retain the original source and checksum in private intake records, and add
synthetic regression tests. Frozen execution copies are not development clones;
upgrade them deliberately without changing running jobs.

## Validation and release

```bash
python -m pip install -e '.[dev,lmdb,analysis,plot]' build
python -m pytest -q
python -m build
```

Check public changes for private paths, generated data, weights, credentials and
unsupported scientific claims. Only reusable source, tests and documentation
belong in releases. Keep `pyproject.toml` and `nnpgen.__version__` aligned.
Fast-forward `main` after integration checks, tag `vX.Y.Z`, publish release notes,
and verify the remote refs and release assets. Preserve provenance outside the
public repository when it includes site-specific paths or scientific records.
