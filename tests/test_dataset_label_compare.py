import json

import numpy as np
import pytest

from nnpgen.dataset.label_compare import compare_label_datasets


def _write_dataset(root, energy, force):
    set_dir = root / "set.000"
    set_dir.mkdir(parents=True)
    np.save(set_dir / "energy.npy", np.asarray(energy, dtype=float))
    np.save(set_dir / "force.npy", np.asarray(force, dtype=float))
    (root / "type.raw").write_text("0\n1\n")
    (root / "type_map.raw").write_text("H\nO\n")


def test_compare_labels_reports_raw_aligned_and_element_metrics(tmp_path):
    reference = tmp_path / "reference"
    prediction = tmp_path / "prediction"
    output = tmp_path / "report"
    ref_force = np.zeros((2, 6))
    pred_force = np.asarray(
        [
            [0.1, 0.0, 0.0, -0.2, 0.0, 0.0],
            [0.0, 0.1, 0.0, 0.0, -0.2, 0.0],
        ]
    )
    _write_dataset(reference, [0.0, 1.0], ref_force)
    _write_dataset(prediction, [0.2, 1.4], pred_force)

    report = compare_label_datasets(reference, prediction, output, "CP2K", "DeepKS")

    assert report["energy"]["raw_total"]["mae"] == pytest.approx(0.3)
    assert report["energy"]["raw_total"]["rmse"] == pytest.approx(np.sqrt(0.1))
    assert report["energy"]["mean_offset_removed"]["rmse"] == pytest.approx(0.1)
    assert report["energy"]["relative_to_first_frame"]["max_abs"] == pytest.approx(0.2)
    assert report["force_by_element"]["H"]["max_abs"] == pytest.approx(0.1)
    assert report["force_by_element"]["O"]["max_abs"] == pytest.approx(0.2)
    assert (output / "frame_metrics.tsv").is_file()
    persisted = json.loads((output / "metrics.json").read_text())
    assert persisted["reference"]["name"] == "CP2K"


def test_compare_labels_rejects_atom_order_mismatch(tmp_path):
    reference = tmp_path / "reference"
    prediction = tmp_path / "prediction"
    _write_dataset(reference, [0.0], np.zeros((1, 6)))
    _write_dataset(prediction, [0.0], np.zeros((1, 6)))
    (prediction / "type.raw").write_text("1\n0\n")
    with pytest.raises(ValueError, match="element orders differ"):
        compare_label_datasets(reference, prediction, tmp_path / "report")


def _geometry_pair(tmp_path):
    reference = tmp_path / "reference"
    prediction = tmp_path / "prediction"
    for root in (reference, prediction):
        _write_dataset(root, [0, 1], np.zeros((2, 6)))
        # Same element order cannot detect swaps of chemically identical atoms.
        (root / "type.raw").write_text("1\n1\n")
    coords = np.arange(12.0).reshape(2, 2, 3)
    np.save(reference / "set.000/coord.npy", coords)
    np.save(prediction / "set.000/coord.npy", coords.reshape(2, -1))
    np.save(reference / "set.000/box.npy", np.eye(3).reshape(1, 9) * 20)
    np.save(prediction / "set.000/box.npy", np.repeat([np.eye(3) * 20], 2, axis=0))
    return reference, prediction


@pytest.mark.parametrize("mismatch", ["frame", "atom", "box"])
def test_compare_does_not_pair_misaligned_geometry(tmp_path, mismatch):
    reference, prediction = _geometry_pair(tmp_path)
    if mismatch == "box":
        field = "box"
        changed = np.eye(3) * 15
    else:
        field = "coord"
        coords = np.load(reference / "set.000/coord.npy")
        changed = coords[::-1] if mismatch == "frame" else coords[:, ::-1]
    np.save(prediction / f"set.000/{field}.npy", changed)
    output = tmp_path / "report"
    with pytest.raises(ValueError, match=rf"{field}\.npy mismatch at frame"):
        compare_label_datasets(reference, prediction, output)
    assert not output.exists()


def test_geometry_tolerance_and_immutable_report(tmp_path):
    reference, prediction = _geometry_pair(tmp_path)
    path = prediction / "set.000/coord.npy"
    coords = np.load(path)
    coords[1, 0] += 0.00001
    np.save(path, coords)
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="mismatch at frame 1"):
        compare_label_datasets(reference, prediction, output)
    report = compare_label_datasets(reference, prediction, output, geometry_atol=0.0001, require_geometry=True)
    assert report["alignment"]["unverified"] == []
    assert report["alignment"]["max_abs_difference_A"]["coord"] == pytest.approx(0.00001)
    original = (output / "metrics.json").read_bytes()
    with pytest.raises(FileExistsError):
        compare_label_datasets(reference, prediction, output, geometry_atol=0.001)
    assert (output / "metrics.json").read_bytes() == original


def test_missing_geometry_is_identified_or_rejected_in_strict_mode(tmp_path):
    reference, prediction = _geometry_pair(tmp_path)
    (prediction / "set.000/coord.npy").unlink()
    with pytest.raises(ValueError, match="require-geometry"):
        compare_label_datasets(reference, prediction, tmp_path / "report", require_geometry=True)
    report = compare_label_datasets(reference, prediction, tmp_path / "report")
    assert report["alignment"]["unverified"] == ["coord"]
    assert report["alignment"]["checked"] == ["elements", "box"]


def test_invalid_label_layout_is_not_reshaped_into_matching_frames(tmp_path):
    reference, prediction = _geometry_pair(tmp_path)
    np.save(prediction / "set.000/energy.npy", [[0, 1]])
    with pytest.raises(ValueError, match="one energy per frame"):
        compare_label_datasets(reference, prediction, tmp_path / "report")


def test_comparison_does_not_publish_partial_plot(tmp_path, monkeypatch):
    from nnpgen.dataset import label_compare

    def fail_plot(*args):
        raise OSError("plot failed")

    reference, prediction = _geometry_pair(tmp_path)
    monkeypatch.setattr(label_compare, "_plot_parity", fail_plot)
    with pytest.raises(OSError, match="plot failed"):
        compare_label_datasets(reference, prediction, tmp_path / "report", plot=True)
    assert not (tmp_path / "report").exists()
