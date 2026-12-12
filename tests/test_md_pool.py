"""Regression checks for safe POSCAR publication and post job status."""

import argparse
import json

import pytest

from nnpgen.md import postprocess, submit


XYZ = '1\nLattice="3 0 0 0 3 0 0 0 3" pbc="T T T"\nFe 1 1 1\n'


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(submit, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(submit, "RUN_ROOT", tmp_path / "runs")

    def no_scheduler(*args, **kwargs):
        pytest.fail("Unexpected scheduler call")

    monkeypatch.setattr(submit.subprocess, "run", no_scheduler)
    return tmp_path


def test_force_does_not_replace_a_run_with_a_stale_pool(project):
    pytest.importorskip("ase")
    run = project / "runs/sample"
    run.mkdir(parents=True)
    (run / "prior").write_text("existing")
    source = project / "input.xyz"
    source.write_text(XYZ)
    pool = project / "pool/sample"
    pool.mkdir(parents=True)
    (pool / "POSCAR").write_text("prior result")
    args = submit.build_parser().parse_args([
        "--job-name", "sample", "--input", str(source), "--lightweight-poscar-only",
        "--poscar-pool-root", str(pool.parent), "--force",
    ])
    with pytest.raises(FileExistsError, match="POSCAR pool"):
        submit.prepare_runs(args)
    assert (run / "prior").read_text() == "existing"
    assert (pool / "POSCAR").read_text() == "prior result"


def test_post_refuses_existing_files_before_cleanup(tmp_path):
    pytest.importorskip("ase")
    frame = tmp_path / "frame"
    frame.mkdir()
    (frame / "final.xyz").write_text(XYZ)
    pooled = tmp_path / "pooled"
    record = tmp_path / "record.json"
    options = postprocess.build_parser().parse_args([
        "--frame-dir", str(frame), "--pooled-poscar-path", str(pooled), "--frame-record", str(record),
        "--lightweight-poscar-only", "true", "--cleanup-frame-dir", "true",
    ])
    for output in (pooled, record):
        output.write_text("existing")
        with pytest.raises(FileExistsError):
            postprocess.run_post(options)
        assert output.read_text() == "existing" and (frame / "final.xyz").read_text() == XYZ
        output.unlink()
    pooled.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        postprocess.run_post(options)
    assert pooled.is_symlink() and not (tmp_path / "missing").exists()


def test_post_log_cleanup_treats_directory_names_literally(tmp_path):
    pytest.importorskip("ase")
    frame, other = tmp_path / "frame[1]", tmp_path / "frame1"
    for path in (frame, other):
        path.mkdir()
        (path / "slurm-1.out").touch()
    (frame / "final.xyz").write_text(XYZ)
    postprocess.run_post(postprocess.build_parser().parse_args([
        "--frame-dir", str(frame), "--lightweight-poscar-only", "true", "--delete-slurm-logs", "true",
    ]))
    assert (other / "slurm-1.out").exists() and not (frame / "slurm-1.out").exists()


@pytest.mark.parametrize("job_id", [None, "2"])
def test_status_requires_post_evidence_and_real_output(project, monkeypatch, job_id):
    frame = project / "runs/sample/system_a/frame_1"
    frame.mkdir(parents=True)
    pool = project / "pooled.vasp"
    path = frame / "frame_info.json"
    data = dict(job_id="1", post_job_id=job_id, post_status="not_submitted",
                paths={"pooled_poscar": str(pool)}, lightweight_poscar_only=True)
    args = argparse.Namespace(run_root=str(project / "runs/sample"))
    monkeypatch.setattr(submit, "_query_job_status_with_reason", lambda _: ("finished", ""))
    path.write_text(json.dumps(data))
    pool.write_text("stale")
    assert submit.run_status(args)["failed"] == 1
    data.update(pooled_written=True, post_status="finished")
    path.write_text(json.dumps(data))
    pool.write_text("")
    assert submit.run_status(args)["failed"] == 1
    pool.write_text("completed POSCAR")
    assert submit.run_status(args)["finished"] == 1


def test_manual_post_checks_all_destinations_before_submitting(project):
    root = project / "runs/sample"
    for i in (1, 2):
        frame = root / "system_a" / f"frame_{i}"
        frame.mkdir(parents=True)
        (frame / "frame_info.json").write_text(json.dumps({"system_name": "system_a"}))
        (frame / "final.xyz").write_text(XYZ)
    destination = project / "pool/sample/system_a/POSCAR_system_a_frame_2.vasp"
    destination.parent.mkdir(parents=True)
    destination.write_text("existing")
    parser = argparse.ArgumentParser()
    submit.add_submit_post_arguments(parser)
    args = parser.parse_args(["--run-root", str(root), "--poscar-pool-root", str(project / "pool")])
    with pytest.raises(FileExistsError):
        submit.run_submit_post(args)
    assert not list(root.rglob("post.sbatch"))
    assert destination.read_text() == "existing"
