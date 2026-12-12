import json
import os

import pytest

from nnpgen.train.paired_benchmark import main, parse_log, summarize


def _manifest(tmp_path, second_loop=(2, 100, 8)):
    rows = []
    for pair, (procs, steps, atoms) in enumerate([(2, 100, 8), second_loop]):
        for model, seconds in [("base", 1.23), ("trial", 1.12)]:
            path = tmp_path / f"{model}-{pair}.log"
            path.write_text(
                f"Loop time of {seconds} on {procs} procs for {steps} steps with {atoms} atoms\n"
            )
            rows.append(dict(model=model, pair=pair, log=path.name, loop_index=0))
    manifest = tmp_path / "timing.json"
    manifest.write_text(json.dumps(dict(baseline="base", candidate="trial", timestep_fs=0.5, runs=rows)))
    return manifest


@pytest.mark.parametrize("extra", ["", " 90.0 |"])
def test_timing_sections_belong_to_selected_loop_with_and_without_cpu_column(tmp_path, extra):
    path = tmp_path / "log.lammps"
    path.write_text(
        "Loop time of 2 on 1 procs for 10 steps with 8 atoms\n"
        f"Pair | 0.1 | 0.2 | 0.3 | 0.0 |{extra} 10.0\n"
        "Loop time of 3.1 on 1 procs for 20 steps with 8 atoms\n"
        f"Pair | 0.3 | 0.4 | 0.5 | 0.0 |{extra} 12.9\n"
        f"Other | | 0.11 | | |{extra} 3.55\n"
    )
    assert parse_log(path, 0, 0.5)["section_s"] == {"Pair": 0.2}
    assert parse_log(path, 1, 0.5)["section_s"] == {"Pair": 0.4, "Other": 0.11}


@pytest.mark.parametrize("different", [(1, 100, 8), (2, 101, 8), (2, 100, 12)])
def test_equally_matched_arms_cannot_pool_disparate_pairs(tmp_path, different):
    with pytest.raises(ValueError, match="cannot pool"):
        summarize(_manifest(tmp_path, different))


def test_manifest_rejects_conflicting_per_arm_timestep(tmp_path):
    path = _manifest(tmp_path)
    spec = json.loads(path.read_text())
    spec["runs"][0]["timestep_fs"] = 1.0
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="timestep_fs differs"):
        summarize(path)


def test_hard_links_do_not_count_as_separate_runs(tmp_path):
    manifest = _manifest(tmp_path)
    (tmp_path / "trial-0.log").unlink()
    os.link(tmp_path / "base-0.log", tmp_path / "trial-0.log")
    with pytest.raises(ValueError, match="multiple independent arms"):
        summarize(manifest)


def test_malformed_timing_cannot_shift_an_explicit_loop_index(tmp_path):
    path = tmp_path / "log.lammps"
    path.write_text(
        "Loop time of 1 on 2 procs for 100 steps with 8 atoms\n"
        "Loop time of 3 on 2 procs for 100 steps with\n"
        "Loop time of 2 on 2 procs for 100 steps with 8 atoms\n"
    )
    with pytest.raises(ValueError, match="malformed loop 1"):
        parse_log(path, 1, 0.5)


def test_benchmark_refuses_existing_report(tmp_path):
    manifest = _manifest(tmp_path)
    output = tmp_path / "reports/benchmark"
    args = ["--manifest", str(manifest), "--output", str(output)]
    main(args)
    expected = (output / "report.json").read_bytes()
    assert (output / "REPORT.md").is_file()
    with pytest.raises(FileExistsError):
        main(args)
    assert (output / "report.json").read_bytes() == expected
