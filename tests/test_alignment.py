"""Periodic example matching independent of descriptor screening."""

import json
import math

import numpy as np
import pytest

pytest.importorskip("ase")
pytest.importorskip("scipy")

from nnpgen.dataset.alignment import match_sites
from nnpgen.dataset.provenance import build_index


def _frame(tmp_path, name, species, xyz, cell=None):
    root = tmp_path / name
    folder = root / "set.003"
    folder.mkdir(parents=True)
    names = list(dict.fromkeys(species))
    (root / "type_map.raw").write_text(" ".join(names))
    (root / "type.raw").write_text(" ".join(str(names.index(s)) for s in species))
    np.save(folder / "box.npy", [np.eye(3) * 10 if cell is None else cell])
    np.save(folder / "coord.npy", np.array([xyz], dtype=float))
    np.save(folder / "force.npy", np.zeros((1, len(species), 3)))
    np.save(folder / "energy.npy", [0.0])
    idx = build_index(root, tmp_path / f"{name}.json")
    return idx, idx.rows[0]


def test_permuted_species_translation_and_periodic_boundaries(tmp_path):
    xyz = np.array([[9.75, 0, 0], [3, 2, 4], [6, 5, 1]])
    a = _frame(tmp_path, "left", "XXY", xyz)
    b = _frame(tmp_path, "right", "YXX", (xyz[[2, 1, 0]] + [1, -3, 7]) % 10)
    result = match_sites(*a, *b)
    assert result["status"] == "COMPUTED"
    assert result["rms_A"] == result["max_A"] == 0
    json.dumps(result, allow_nan=False)


def test_same_species_all_anchor_candidates(tmp_path):
    xyz = np.array([[0, 0, 0], [3, 0, 0], [8, 0, 0]])
    a = _frame(tmp_path, "left", "XXX", xyz)
    b = _frame(tmp_path, "right", "XXX", (xyz + [4, 0, 0]) % 10)
    assert match_sites(*a, *b)["max_A"] == 0


def test_triclinic_minimum_image_and_mean_translation_refinement(tmp_path):
    cell = np.array([[2., 0, 0], [1.9, .3, 0], [0, 0, 3.]])
    displacement = np.array([.47, .47, 0]) @ cell
    base = np.array([.2, .2, .2])
    a = _frame(tmp_path, "left", "XY", [[0, 0, 0], base], cell)
    b = _frame(tmp_path, "right", "XY", [[0, 0, 0], base + displacement], cell)
    result = match_sites(*a, *b)
    expected = np.linalg.norm(displacement - cell[1]) / 2
    assert result["rms_A"] == pytest.approx(expected)
    assert result["max_A"] == pytest.approx(expected)


def test_no_rotation_or_cross_species_assignment(tmp_path):
    a = _frame(tmp_path, "left", "XY", [[0, 0, 0], [1, 0, 0]])
    b = _frame(tmp_path, "rotated", "XY", [[0, 0, 0], [0, 1, 0]])
    c = _frame(tmp_path, "swapped", "YX", [[0, 0, 0], [1, 0, 0]])
    assert match_sites(*a, *b)["rms_A"] == pytest.approx(math.sqrt(.5))
    assert match_sites(*a, *c)["rms_A"] == pytest.approx(1.0)


def test_unequal_cells_compositions_and_large_searches_are_explicit(tmp_path):
    a = _frame(tmp_path, "left", "X", [[1, 2, 3]])
    b = _frame(tmp_path, "different", "X", [[1, 2, 3]], np.eye(3) * 11)
    c = _frame(tmp_path, "other", "Z", [[1, 2, 3]])
    d = _frame(tmp_path, "large", "X" * 256, np.zeros((256, 3)))
    for first, second in [(a, b), (a, c), (d, d)]:
        result = match_sites(*first, *second)
        assert result["status"] == "UNVERIFIED" and result["reason"]
        assert result["rms_A"] is None and result["max_A"] is None


def test_reject_stale_coordinates(tmp_path):
    a = _frame(tmp_path, "one", "X", [[1, 2, 3]])
    np.save(a[0].root / "set.003/coord.npy", [[[3, 2, 1]]])
    with pytest.raises(ValueError, match="changed"):
        match_sites(*a, *a)


def test_only_requested_closest_examples_receive_site_matches(tmp_path):
    from nnpgen.dataset.similarity import similarity_report

    a, _ = _frame(tmp_path, "example", "XX", [[0, 0, 0], [1, 0, 0]])
    b, _ = _frame(tmp_path, "reference", "XX", [[4, 0, 0], [3, 0, 0]])
    default = similarity_report(a.path, against=b.path)["compositions"][0]
    assert "site_match" not in default["closest"][0]
    result = similarity_report(a.path, against=b.path, match_examples=True, all_neighbors=True)
    group = result["compositions"][0]
    assert group["closest"][0]["site_match"]["rms_A"] == 0
    assert "site_match" not in group["nearest"][0] and "site_match" not in group["most_distant"][0]
