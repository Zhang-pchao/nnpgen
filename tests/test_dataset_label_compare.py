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
