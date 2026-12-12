"""Check controller path isolation without contacting a scheduler or SSH host."""

import json
import os

import pytest

from nnpgen.dft import controller


@pytest.fixture
def parse(tmp_path, monkeypatch):
    plans = tmp_path / "plans"
    plans.mkdir()
    (plans / "stage1_manifest.json").write_text('{"entries": []}')
    primary = tmp_path / "primary"
    alternate = tmp_path / "alternate"
    for key, value in {
        "DEFAULT_JOB_NAME": "stage2_dft",
        "ALLOWED_11_ROOT": tmp_path,
        "DEFAULT_PLAN_ROOT": plans,
        "RUN_ROOT": tmp_path / "runs",
        "DEFAULT_STAGE1_MANIFEST": plans / "stage1_manifest.json",
        "DEFAULT_STAGE1_RUN_ROOT": tmp_path / "inputs",
        "ALLOWED_15_ROOT": tmp_path / "pbs",
        "VASP15_RUN_ROOT": tmp_path / "standalone-run",
        "ALLOWED_27_ROOT": primary,
        "ALLOWED_27_USERS_ROOT": alternate,
        "ALLOWED_SLURM_ROOTS": (primary, alternate),
        "_SSH_EXTRA_ARGS": [],
        "_PBS_POLICY": {},
    }.items():
        monkeypatch.setattr(controller, key, value)
    monkeypatch.setattr(controller, "_run", lambda *a, **kw: pytest.fail("Unexpected external command"))
    parser = controller.build_parser()

    def options(command, *args):
        common = ["--no-submit", "--walltime", "01:00:00"] if command == "controller" else []
        return parser.parse_args([command, *common, *args])

    return options


def test_controller_and_status_isolate_campaigns(tmp_path, parse, capsys):
    plans = tmp_path / "plans"
    runs = tmp_path / "runs"
    controller.run_controller(parse("controller"))
    legacy = runs / "stage2_dft" / "controller"
    first = (plans / "stage2_dft_manifest.json").read_bytes()
    notes = (plans / "scheduler_notes.md").read_bytes()
    assert (plans / "stage2_dft_record.md").is_file()
    state = json.loads((legacy / "controller_state.json").read_text())
    assert state["run_root_remote"] == str(tmp_path / "standalone-run" / "stage2_dft")
    (legacy / "controller.pid").write_text(str(os.getpid()))

    name = "campaign-2.v1"
    controller.run_controller(parse("controller", "--backend", "slurm_dual", "--slurm-host", "first",
                                    "--slurm-alt-host", "second", "--job-name", name))
    directory = runs / name / "controller"
    state_path = directory / "controller_state.json"
    state = json.loads(state_path.read_text())
    assert state["job_name"] == name
    assert state["run_root_remote"] == str(tmp_path / "primary" / "run" / name)
    assert state["run_root_28"] == str(tmp_path / "alternate" / "run" / name)
    assert (plans / f"{name}_record.md").is_file()
    assert (plans / f"{name}_scheduler_notes.md").is_file()
    assert (plans / "stage2_dft_manifest.json").read_bytes() == first
    assert (plans / "scheduler_notes.md").read_bytes() == notes
    assert name in (directory / "controller.log").read_text()
    assert name not in (legacy / "controller.log").read_text()
    assert controller.run_controller_status(parse("status"))["controller_active"]
    state["stop_reason"] = "custom_stop"
    state_path.write_text(json.dumps(state))
    capsys.readouterr()
    status = controller.run_controller_status(parse("status", "--job-name", name))
    assert status["backend"] == "slurm_dual"
    assert not status["controller_active"]
    assert "controller_stop_reason=custom_stop" in capsys.readouterr().out


def test_explicit_paths_win_even_before_job_name(parse):
    options = ["--controller-state", "state", "--stage2-manifest", "manifest", "--pid-file", "pid"]
    status = parse("status", *options, "--job-name", "sample")
    run = parse("controller", *options, "--run-root-15", "pbs", "--slurm-run-root", "slurm",
                "--run-root-28", "alt", "--controller-log", "log", "--record-path", "record",
                "--scheduler-notes", "notes", "--job-name", "sample")
    for args in (status, run):
        controller._resolve_controller_paths(args)
        assert (args.controller_state, args.stage2_manifest, args.pid_file) == ("state", "manifest", "pid")
    assert (run.run_root_15, run.run_root_27, run.run_root_28) == ("pbs", "slurm", "alt")
    assert (run.controller_log, run.record_path, run.scheduler_notes) == ("log", "record", "notes")


@pytest.mark.parametrize("name", ["", ".", "..", "../other", "a/b", r"a\b", "/rooted", "a\nb"])
def test_invalid_job_names_fail_before_access(parse, tmp_path, name):
    with pytest.raises(ValueError, match="--job-name"):
        controller.run_controller(parse("controller", "--job-name", name))
    with pytest.raises(ValueError, match="--job-name"):
        controller.run_controller_status(parse("status", "--job-name", name))
    assert not (tmp_path / "runs").exists()
    assert sorted(p.name for p in (tmp_path / "plans").iterdir()) == ["stage1_manifest.json"]


def test_pbs_checks_base_and_independent_run_root(parse, tmp_path):
    base = tmp_path / "pbs"
    run = tmp_path / "standalone-run"
    run.mkdir()
    (run / "link").symlink_to(tmp_path, target_is_directory=True)
    controller._assert_under_15(base / "custom")
    controller._assert_under_15(run / "custom")
    for path in (tmp_path / "standalone-run-other", run / "task" / ".." / "other", run / "link" / "other"):
        with pytest.raises(ValueError, match="outside configured VASP"):
            controller.run_controller(parse("controller", "--pbs-run-root", str(path)))
    assert not (tmp_path / "runs").exists()
