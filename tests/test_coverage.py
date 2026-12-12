"""Coverage reports use exact composition keys and verified source snapshots."""

import argparse
import json
import math

import numpy as np
import pytest

from nnpgen.dataset import coverage
from nnpgen.dataset.provenance import build_index


def _index(tmp_path, label, systems, *, annotate=True):
    root = tmp_path / label
    table = ["system\tset\tframe\tsource_id\tsource_frame"]
    for name, (species, energies, peaks, volumes) in systems.items():
        system = root / name
        directory = system / "set.001"
        directory.mkdir(parents=True)
        names = sorted(set(species)) + ["unused"]
        (system / "type_map.raw").write_text(" ".join(names))
        (system / "type.raw").write_text(" ".join(str(names.index(s)) for s in species))
        n = len(species)
        force = np.zeros((len(energies), n, 3))
        force[:, 0, 1] = peaks
        np.save(directory / "coord.npy", np.zeros_like(force))
        np.save(directory / "force.npy", force)
        np.save(directory / "energy.npy", np.array(energies, dtype=float) * n)
        np.save(directory / "box.npy", [np.diag([1., 1., volume]) for volume in volumes])
        table.extend(f"{name}\tset.001\t{i}\tsource-{i % 2}\t{i}" for i in range(len(energies)))
    if annotate:
        (root / "sources.tsv").write_text("\n".join(table) + "\n")
    path = tmp_path / f"{label}.json"
    build_index(root, path)
    return path


def test_frame_weighted_distributions_and_sources(tmp_path):
    path = _index(tmp_path, "one", {
        "a": (["H", "O"], [1, 2, 3], [0, 3, 5], [2, 4, 6]),
        "b": (["O", "H"], [2], [1], [8]),
    })
    report = coverage.coverage_report(path)
    assert report["schema"] == "nnpgen.coverage.v1" and report["status"] == "PASS"
    assert report["against"] is None and not report["findings"]
    assert report["index"]["frames_by_source"] == {"source-0": 3, "source-1": 1}
    assert report["index"]["elements"] == {"H": {"atoms": 4, "frames": 4}, "O": {"atoms": 4, "frames": 4}}
    composition, = report["compositions"]
    assert composition["frames"] == 4 and composition["composition_key"] == [["H", 1], ["O", 1]]
    metrics = composition["index"]
    assert metrics["energy_per_atom_eV"] == pytest.approx(
        {"min": 1, "p05": 1.15, "median": 2, "p95": 2.85, "max": 3})
    assert metrics["max_force_eV_per_A"]["median"] == 2
    assert metrics["rms_force_eV_per_A"]["max"] == pytest.approx(5 / math.sqrt(2))
    assert metrics["volume_per_atom_A3"]["median"] == pytest.approx(2.5)
    assert metrics["number_density_atoms_per_A3"]["median"] == pytest.approx((.5 + 1/3) / 2)


def test_unseen_and_outside_counts_are_per_primary_frame(tmp_path):
    primary = _index(tmp_path, "test", {
        "shared": (["X"], [0, 2, 4], [1, 2, 3], [1, 1, 2]),
        "larger": (["X", "X"], [1], [1], [1]),
        "new": (["Z"], [1, 1], [1, 1], [1, 1]),
    })
    reference = _index(tmp_path, "train", {
        "same": (["X"], [1, 1], [1, 2], [1, 1]),
        "extra": (["Y"], [7], [1], [1]),
    })
    result = coverage.coverage_report(primary, against=reference, max_examples=1)
    assert result["status"] == "WARN" and not result["policy_failed"]
    findings = result["findings"]
    assert findings["unseen_element"]["elements"] == ["Z"]
    assert findings["unseen_element"]["count"] == 2
    assert findings["unseen_composition"]["count"] == 3
    assert all(len(f["examples"]) == 1 for f in findings.values())
    assert findings["outside_reference_range"]["count"] == 3
    example = findings["outside_reference_range"]["examples"][0]
    assert example["location"]["system"] == "shared" and example["location"]["frame"] == 0
    assert example["outside"] == {"energy_per_atom_eV": 0.0}
    by_name = {entry["composition"]: entry for entry in result["compositions"]}
    assert by_name["Y1"]["index"] is None and by_name["X2"]["against"] is None
    assert "comparison" not in by_name["X2"]
    metrics = by_name["X1"]["comparison"]["metrics"]
    energy = metrics["energy_per_atom_eV"]
    assert energy["above"] == 2 and energy["below"] == 1
    assert energy["wasserstein_1"] == pytest.approx(5 / 3)
    assert metrics["number_density_atoms_per_A3"]["below"] == 1
    assert metrics["max_force_eV_per_A"]["above"] == 1


def test_unchanged_distribution_and_missing_annotations(tmp_path, capsys):
    system = {"s": (["X"], [2], [0], [1])}
    a = _index(tmp_path, "a", system)
    b = _index(tmp_path, "b", system, annotate=False)
    parser = argparse.ArgumentParser()
    coverage.add_arguments(parser)
    output = tmp_path / "report.json"
    args = parser.parse_args(["--index", str(a), "--against", str(b), "--output", str(output),
                              "--max-examples", "0", "--fail-on", "warning"])
    with pytest.raises(ValueError, match="fail-on"):
        coverage.run(args)
    report = json.loads(output.read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert report["policy_failed"] and report["status"] == "UNVERIFIED"
    assert report["against"]["frames_without_source"] == 1 and not report["against"]["missing_source_examples"]
    for metric in report["compositions"][0]["comparison"]["metrics"].values():
        assert metric == {"wasserstein_1": 0.0, "below": 0, "above": 0}
    with pytest.raises(FileExistsError):
        coverage.run(args)
    assert json.loads(output.read_text()) == report


def test_rejects_modified_reference_and_outputs_inside_either_root(tmp_path):
    system = {"s": (["X"], [2], [0], [1])}
    a = _index(tmp_path, "a", system)
    b = _index(tmp_path, "b", system)
    for name in ("a", "b"):
        path = tmp_path / name / "coverage.json"
        with pytest.raises(ValueError, match="outside"):
            coverage.coverage_report(a, against=b, output=path)
        assert not path.exists()
    np.save(tmp_path / "b/s/set.001/energy.npy", [4.0])
    output = tmp_path / "failed.json"
    with pytest.raises(ValueError, match="changed"):
        coverage.coverage_report(a, against=b, output=output)
    assert not output.exists()


@pytest.mark.parametrize("volume", [0, -1])
def test_unphysical_cell_is_not_silently_dropped(tmp_path, volume):
    path = _index(tmp_path, "bad", {"s": (["X"], [1], [1], [volume])})
    with pytest.raises(ValueError, match="cell"):
        coverage.coverage_report(path)


def test_exact_composition_keys_do_not_merge_same_formula_text(tmp_path):
    path = _index(tmp_path, "types", {
        "a": (["X1"], [2], [1], [1]),
        "b": (["X"] * 11, [5], [1], [11]),
    })
    result = coverage.coverage_report(path)
    first, second = result["compositions"]
    assert first["composition"] == second["composition"] == "X11"
    assert first["composition_key"] != second["composition_key"]
    assert first["frames"] == second["frames"] == 1


def test_cli_verifies_then_reports_unseen_test_composition(tmp_path, capsys):
    from nnpgen.cli import main

    test = _index(tmp_path, "test", {"t": (["X", "X"], [0], [1], [1])})
    train = _index(tmp_path, "train", {"m": (["X"], [0], [1], [1])})
    main(["dataset", "coverage", "--index", str(test), "--against", str(train)])
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "WARN" and report["findings"]["unseen_composition"]["count"] == 1
    assert report["findings"]["unseen_element"]["count"] == 0
    assert report["findings"]["outside_reference_range"]["count"] == 0
