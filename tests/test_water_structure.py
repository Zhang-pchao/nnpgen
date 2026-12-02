import numpy as np

from nnpgen.analysis.water_structure import (
    analyze_frame,
    classify_coordination,
    minimum_image,
)


def test_minimum_image_orthorhombic():
    cell = np.diag([10.0, 10.0, 10.0])
    delta = np.array([[9.0, 0.0, 0.0], [-9.0, 0.0, 0.0]])
    np.testing.assert_allclose(
        minimum_image(delta, cell), [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    )


def test_coordination_classes():
    assert classify_coordination(np.array([2, 2, 2])) == 0
    assert classify_coordination(np.array([1, 2, 3])) == 1
    assert classify_coordination(np.array([1, 1, 4])) == 2


def test_neutral_frame_and_hydrogen_bond():
    oxygen = np.array([[2.0, 2.0, 2.0], [4.7, 2.0, 2.0]])
    hydrogen = np.array(
        [
            [2.96, 2.0, 2.0],
            [2.0, 2.96, 2.0],
            [5.66, 2.0, 2.0],
            [4.7, 2.96, 2.0],
        ]
    )
    coords = np.vstack([oxygen, hydrogen])
    result = analyze_frame(
        coords,
        np.diag([12.0, 12.0, 12.0]),
        np.array([0, 1]),
        np.array([2, 3, 4, 5]),
    )
    assert result["state"] == 0
    assert result["hb_edges"] == 1
    assert result["largest_component"] == 2
    np.testing.assert_allclose(result["nearest_oh"], 0.96)


def test_single_ion_pair_keeps_neutral_stoichiometry():
    oxygen = np.array([[2.0, 2.0, 2.0], [6.0, 2.0, 2.0]])
    hydrogen = np.array(
        [
            [2.96, 2.0, 2.0],
            [2.0, 2.96, 2.0],
            [2.0, 2.0, 2.96],
            [6.96, 2.0, 2.0],
        ]
    )
    result = analyze_frame(
        np.vstack([oxygen, hydrogen]),
        np.diag([12.0, 12.0, 12.0]),
        np.array([0, 1]),
        np.array([2, 3, 4, 5]),
    )
    assert result["state"] == 1
    assert sorted(result["coordination"].tolist()) == [1, 3]
