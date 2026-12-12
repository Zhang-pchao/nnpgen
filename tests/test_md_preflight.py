"""MACE submission checks, using only local files and a fake scheduler."""

import argparse
import json
import subprocess

import pytest

from nnpgen.md import stage1_control, submit


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    pytest.importorskip("ase")
    monkeypatch.setattr(submit, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(stage1_control, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(submit, "RUN_ROOT", tmp_path / "runs")
    monkeypatch.setattr(submit.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected scheduler call"))
    source = tmp_path / "input.xyz"
    source.write_text('1\nLattice="3 0 0 0 3 0 0 0 3" pbc="T T T"\nFe 1 1 1\n' * 2)
    return submit.build_parser().parse_args([
        "--job-name", "sample", "--input", str(source),
        "--template", str(submit.DEFAULT_CONFIG.md_template), "--model-path", str(tmp_path / "missing.model"),
    ])


def _control(root, *extra):
    parser = argparse.ArgumentParser()
    stage1_control.add_stage1_control_arguments(parser)
    return stage1_control.run_stage1_submit_controlled(parser.parse_args(["--run-root", str(root), *extra]))


def test_check_real_model_before_force_archives_existing_run(inputs, tmp_path):
    prior = tmp_path / "runs/sample"
    prior.mkdir(parents=True)
    (prior / "old").write_text("existing")
    inputs.force = True
    with pytest.raises(FileNotFoundError, match="MACE model"):
        submit.run_prepare_or_submit(inputs, do_submit=True)
    (tmp_path / "missing.model").touch()
    with pytest.raises(ValueError, match="Empty MACE model"):
        submit.run_prepare_or_submit(inputs, do_submit=True)
    assert (prior / "old").read_text() == "existing"
    assert list(prior.parent.iterdir()) == [prior]


@pytest.mark.parametrize("submit_dry_run", [True, False])
def test_prepare_and_dry_run_allow_later_model_staging(inputs, submit_dry_run):
    inputs.dry_run = submit_dry_run
    root, prepared, jobs, _, _ = submit.run_prepare_or_submit(inputs, do_submit=submit_dry_run)
    assert len(prepared) == 2 and not jobs["md"]
    assert _control(root, "--dry-run")["planned"] == 2
    with pytest.raises(FileNotFoundError, match="MACE model"):
        _control(root)


@pytest.mark.parametrize("filename", ["traj.xyz", "final.xyz", "POSCAR"])
def test_failed_retry_checks_later_frames_before_first_submission(inputs, tmp_path, filename):
    (tmp_path / "missing.model").write_bytes(b"fixture")
    root, prepared, _, _ = submit.prepare_runs(inputs)
    second = prepared[1]
    info_path = second["frame_info_path"]
    info = json.loads(info_path.read_text())
    info["status"] = "failed"
    del info["md_parameters"]["builtin_mace"]  # Pre-upgrade scripts.
    info_path.write_text(json.dumps(info))
    output = second["frame_dir"] / filename
    output.write_text("original")
    assert _control(root, "--retry-failed", "--dry-run")["failed"] == 1
    with pytest.raises(FileExistsError, match="md submit-post"):
        _control(root, "--retry-failed")
    with pytest.raises(FileExistsError, match="Existing MD output"):
        submit.submit_runs(prepared, dry_run=False, lightweight=False)
    assert output.read_text() == "original"
    assert json.loads(prepared[0]["frame_info_path"].read_text())["job_id"] is None


@pytest.mark.parametrize("custom", [False, True])
def test_clean_submission_uses_explicit_template_contract(inputs, tmp_path, monkeypatch, custom):
    if custom:
        template = tmp_path / "custom.sbatch"
        template.write_text("#!/bin/sh\nexternal-engine {input_xyz_shell}\n")
        inputs.template = str(template)
        monkeypatch.setattr(submit, "DEFAULT_TEMPLATE", template)
    else:
        (tmp_path / "missing.model").write_bytes(b"fixture")
    calls = []

    def fake_submit(command, **kwargs):
        assert command[0] == "sbatch"
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, f"Submitted batch job {len(calls)}\n")

    monkeypatch.setattr(submit.subprocess, "run", fake_submit)
    _, _, jobs, _, _ = submit.run_prepare_or_submit(inputs, do_submit=True)
    assert jobs["md"] == ["1", "2"]
