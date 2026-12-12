"""Common final checks for read-only dataset reports."""

import numpy as np
import pytest

from nnpgen.dataset import coverage, provenance, quality, similarity, temporal


@pytest.fixture(params=[quality.quality_report, temporal.temporal_report,
                        similarity.similarity_report, coverage.coverage_report])
def audit(request, tmp_path):
    def index(name):
        root = tmp_path / name
        folder = root / "set.000"
        folder.mkdir(parents=True)
        (root / "type.raw").write_text("0\n")
        (root / "type_map.raw").write_text("H\n")
        np.save(folder / "coord.npy", np.zeros((1, 3)))
        np.save(folder / "force.npy", np.zeros((1, 3)))
        np.save(folder / "energy.npy", np.zeros(1))
        np.save(folder / "box.npy", np.eye(3)[None])
        return provenance.build_index(root, tmp_path / f"{name}.json")

    return request.param, index("primary"), index("reference")


def test_late_symlink_cannot_redirect_output_inside_reference(audit, tmp_path, monkeypatch):
    report, primary, reference = audit
    output = tmp_path / "reports/result.json"
    original = provenance.Index.check_unchanged

    def redirect(index):
        original(index)
        if index.path == reference.path and not output.parent.exists():
            output.parent.symlink_to(reference.root, target_is_directory=True)

    monkeypatch.setattr(provenance.Index, "check_unchanged", redirect)
    with pytest.raises(ValueError, match="outside"):
        report(primary.path, against=reference.path, output=output)
    assert not output.exists()


def test_reference_must_remain_unchanged_even_without_output(audit, monkeypatch):
    report, primary, reference = audit
    original = provenance.load_index

    def load_and_change(path):
        verified = original(path)
        if verified.path == reference.path:
            verified.path.write_text("{}")
        return verified

    monkeypatch.setattr(provenance, "load_index", load_and_change)
    with pytest.raises(ValueError, match="changed"):
        report(primary.path, against=reference.path)
