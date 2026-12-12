"""Controller host and template resolution without SSH or scheduler commands."""

import argparse
import json
from unittest.mock import patch

import pytest

from nnpgen.dft import controller


@pytest.fixture
def options(tmp_path, monkeypatch):
    monkeypatch.setattr(controller, "DEFAULT_REMOTE_HOST", "login")
    monkeypatch.setattr(controller, "ALLOWED_11_ROOT", tmp_path)
    monkeypatch.setattr(controller, "_SSH_EXTRA_ARGS", [])
    monkeypatch.setattr(controller, "_PBS_POLICY", {})
    monkeypatch.delenv("NNPGEN_SLURM_HOST", raising=False)
    monkeypatch.delenv("NNPGEN_SLURM_ALT_HOST", raising=False)
    monkeypatch.setattr(controller, "_run", lambda *a, **kw: pytest.fail("Unexpected external command"))

    def parse(*extra):
        parser = argparse.ArgumentParser()
        controller.add_controller_arguments(parser)
        args = parser.parse_args([
            "--walltime", "01:00:00", "--no-submit",
            "--slurm-incar-template", "primary/INCAR",
            "--slurm-potcar-source", "primary/potentials",
            "--slurm-vasp-env-script", "primary/setup.sh",
            "--incar-template-28", "second/INCAR",
            "--potcar-source-28", "second/potentials",
            "--vasp-env-script-28", "second/setup.sh", *extra,
        ])
        for field in ("stage1_manifest", "stage1_run_root", "stage2_manifest", "record_path",
                      "controller_state", "controller_log", "pid_file", "scheduler_notes"):
            setattr(args, field, str(tmp_path / field))
        (tmp_path / "stage1_manifest").write_text('{"entries": []}')
        (tmp_path / "stage1_run_root").mkdir()
        return args

    return parse


def _settings(tmp_path, args):
    with patch.object(controller, "_ensure_scheduler_notes") as notes:
        controller.run_controller(args)
    settings = notes.call_args.args[2]
    state = json.loads((tmp_path / "controller_state").read_text())
    manifest = json.loads((tmp_path / "stage2_manifest").read_text())
    for field in ("host_27", "host_28"):
        assert state[field] == manifest[field] == settings[field]
    assert state["remote_host"] == manifest["remote_host"]
    return settings, state["remote_host"]


@pytest.mark.parametrize("extra,expected", [
    ([], "login"),
    (["--slurm-host", "primary-host", "--slurm-alt-host", "other"], "primary-host"),
    (["--host-27", "old", "--host-28", "new", "--remote-host", "new"], "new"),
])
def test_single_slurm_uses_primary_inputs_even_with_duplicate_hosts(tmp_path, options, extra, expected):
    cfg, host = _settings(tmp_path, options("--backend", "slurm", *extra))
    assert cfg["host_27"] == host == expected
    assert cfg["host_28"] == ""
    assert cfg["incar_template_by_host"] == {host: "primary/INCAR"}
    assert cfg["potcar_source_by_host"] == {host: "primary/potentials"}
    assert cfg["env_script_by_host"] == {host: "primary/setup.sh"}
    parser = argparse.ArgumentParser()
    controller.add_controller_status_arguments(parser)
    status_args = parser.parse_args([
        "--stage1-run-root", str(tmp_path / "stage1_run_root"),
        "--stage2-manifest", str(tmp_path / "stage2_manifest"),
        "--controller-state", str(tmp_path / "controller_state"),
        "--pid-file", str(tmp_path / "pid_file"),
    ])
    status = controller.run_controller_status(status_args)
    assert status["remote_host"] == status["host_27"] == host
    assert status["host_28"] == ""


def test_dual_slurm_preserves_primary_and_alternate_inputs(tmp_path, options, monkeypatch):
    monkeypatch.setenv("NNPGEN_SLURM_HOST", "first")
    cfg, host = _settings(tmp_path, options("--backend", "slurm_dual", "--slurm-alt-host", "other"))
    assert host == "first,other"
    assert cfg["incar_template_by_host"] == {"first": "primary/INCAR", "other": "second/INCAR"}
    assert cfg["potcar_source_by_host"] == {"first": "primary/potentials", "other": "second/potentials"}
    assert cfg["env_script_by_host"] == {"first": "primary/setup.sh", "other": "second/setup.sh"}


@pytest.mark.parametrize("extra", [[], ["--host-27", ""], ["--host-28", " "], ["--host-28", " login "]])
def test_dual_rejects_ambiguous_hosts_before_controller_writes(tmp_path, options, extra):
    with pytest.raises(ValueError, match="distinct nonempty"):
        controller.run_controller(options("--backend", "slurm_dual", *extra))
    assert not (tmp_path / "pid_file").exists()
    assert not (tmp_path / "stage2_manifest").exists()


def test_single_slurm_preflight_rejects_missing_destination(tmp_path, options):
    args = options("--backend", "slurm", "--slurm-host", "", "--slurm-partitions", "batch",
                   "--slurm-partition-cores", "batch=2")
    args.no_submit = False
    with pytest.raises(ValueError, match="--slurm-host or --remote-host"):
        controller.run_controller(args)
    assert not (tmp_path / "pid_file").exists()
