"""Shared input verification and non-replacing report publication for dataset audits."""

from pathlib import Path

from ..utils import write_new_json
from . import provenance


def _report_path(output, primary, reference):
    if output is None:
        return None
    path = Path(output).expanduser()
    if path.is_symlink() or path.exists():
        raise FileExistsError(f"Choose a new report path: {path}")
    path = path.resolve()
    if any(path.is_relative_to(index.root) for index in (primary, reference) if index is not None):
        raise ValueError("Write the report outside the dataset roots")
    return path


def prepare(index, against, output):
    """Verify both inputs and reject unsafe destinations before expensive work."""
    primary = provenance.load_index(index)
    reference = provenance.load_index(against) if against is not None else None
    return primary, reference, _report_path(output, primary, reference)


def finish(primary, reference, output, report):
    """Check for mid-audit writes even when no JSON file was requested."""
    primary.check_unchanged()
    if reference is not None:
        reference.check_unchanged()
    if output is not None:
        # A directory along the output path may have become a symlink.
        write_new_json(_report_path(output, primary, reference), report)
    return report
