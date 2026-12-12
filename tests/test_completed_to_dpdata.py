"""Exercise completed controller runs without opening any SSH connections."""

import argparse
import json
from pathlib import Path

import pytest

from nnpgen.dft import completed_to_dpdata as completed


def _state(root, name, **metadata):
    path = root / name / "controller" / "controller_state.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "run_root_remote": f"/runs/{name}",
        "status_counts": {"total": 4, "finished": 4},
        **metadata,
    }))


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(completed, "_run", lambda *_: pytest.fail("Unexpected remote operation"))
    parser = argparse.ArgumentParser()
    completed.add_stage2_completed_to_dpdata_arguments(parser)

    def invoke(*options):
        args = parser.parse_args([
            "--controller-run-root", str(tmp_path), "--output-root", "/exports",
            "--remote-host", "primary", "--summary-path", str(tmp_path / "summary.json"),
            *options,
        ])
        return completed.run_stage2_completed_to_dpdata(args)

    return invoke


@pytest.mark.parametrize("metadata, message", [
    ({"backend": "slurm_dual", "remote_host": "primary,secondary", "run_root_28": "/runs/b"}, "dft archive"),
    ({"backend": "slurm_dual"}, "dft archive"),
    ({"remote_host": "primary,secondary"}, "dft archive"),
    ({"run_root_28": "/runs/b"}, "dft archive"),
    ({"backend": "slurm", "remote_host": "secondary"}, "--remote-host"),
])
@pytest.mark.parametrize("options", [(), ("--dry-run",)])
def test_validate_entire_batch_before_any_side_effect(run, tmp_path, metadata, message, options):
    _state(tmp_path, "stage2_a")
    _state(tmp_path, "stage2_b", **metadata)
    with pytest.raises(ValueError, match=message):
        run(*options)
    assert not (tmp_path / "summary.json").exists()


def test_scan_scope_and_legacy_states(run, tmp_path):
    _state(tmp_path, "other_job", backend="slurm_dual")
    _state(tmp_path, "stage2_a", status_counts={"total": "4", "finished": "4"})
    # PBS can carry unused Slurm host defaults. Only the actual target is binding.
    _state(tmp_path, "stage2_b", backend="pbs", remote_host="primary", host_28="unused", run_root_28="")
    _state(tmp_path, "stage2_c", remote_host="other")
    _state(tmp_path, "stage2_d", backend="slurm_dual")
    report = run("--exclude-regex", "_c$", "--limit-stage2", "2", "--dry-run")
    assert [r["stage2_name"] for r in report["results"]] == ["stage2_a", "stage2_b"]
    assert [r["expected_frames"] for r in report["results"]] == [4, 4]


def test_preview_without_explicit_host_rejects_mixed_batch(run, tmp_path):
    _state(tmp_path, "stage2_a", remote_host="primary")
    _state(tmp_path, "stage2_b", remote_host="secondary")
    with pytest.raises(ValueError, match="--remote-host"):
        run("--remote-host", "", "--dry-run")
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize("limit, expected, actual", [
    (0, 4, 4), (2, 2, 2), (9, 4, 4),
    (0, 4, 3), (2, 2, 1), (2, 2, 3), (9, 4, 5),
])
def test_check_converted_count_against_controller_and_limit(run, monkeypatch, tmp_path, limit, expected, actual):
    _state(tmp_path, "stage2_one", backend="slurm", remote_host="primary")
    commands = []

    def fake_remote(cmd):
        commands.append(cmd)
        if cmd[0] == "scp" and cmd[1].endswith("/convert_summary.json"):
            Path(cmd[2]).write_text(json.dumps({"frames_converted": actual, "group_count": 2}))

    monkeypatch.setattr(completed, "_ssh", lambda *args: fake_remote(["ssh", *args]))
    monkeypatch.setattr(completed, "_run", fake_remote)
    args = ["--max-frames-per-stage2", str(limit)]
    if actual == expected:
        report = run(*args)
        assert report["converted"] == 1
    else:
        with pytest.raises(RuntimeError, match="1 conversions failed"):
            run(*args)
        report = json.loads((tmp_path / "summary.json").read_text())
        assert report["converted"] == 0 and report["failed"] == 1
        assert report["results"][0]["error"]
    row = report["results"][0]
    assert row["expected_frames"] == expected and row["frames"] == actual
    command = next(cmd[-1] for cmd in commands if cmd[0] == "ssh" and "bash -lc" in cmd[-1])
    if limit:
        assert f"--max-frames {limit}" in command
    else:
        assert "--max-frames" not in command


@pytest.mark.parametrize("option", ["--max-frames-per-stage2", "--limit-stage2"])
def test_negative_limit_cannot_select_everything(run, tmp_path, option):
    _state(tmp_path, "stage2_a")
    with pytest.raises(ValueError, match=option):
        run(option, "-1")
    assert not (tmp_path / "summary.json").exists()
