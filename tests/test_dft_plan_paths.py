"""Exercise planning and both prepare commands without contacting a remote host."""

import argparse
import json
from pathlib import Path

import pytest

from nnpgen.dft import pbs_flow, plan, prepare_vasp_manifest as vasp


@pytest.fixture
def roots(tmp_path, monkeypatch):
    smoke, run = tmp_path / "trial", tmp_path / "production"
    for module in (plan, pbs_flow, vasp):
        monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    for module, smoke_key, run_key in (
        (plan, "VASP15_SMOKE_ROOT", "VASP15_RUN_ROOT"),
        (vasp, "ALLOWED_15_SMOKE_ROOT", "ALLOWED_15_RUN_ROOT"),
        (pbs_flow, "ALLOWED_15_SMOKE", "ALLOWED_15_RUN"),
    ):
        monkeypatch.setattr(module, smoke_key, smoke)
        monkeypatch.setattr(module, run_key, run)
    monkeypatch.setattr(pbs_flow, "ALLOWED_15_ROOT", tmp_path / "shared")
    return smoke, run


def make_plan(tmp_path, *extra):
    pool = tmp_path / "pool" / "sample" / "system_xyz"
    pool.mkdir(parents=True)
    for index in (3, 1, 2):
        poscar = pool / f"frame_{index:06d}.vasp"
        poscar.write_text("sample\n1\n1 0 0\n0 1 0\n0 0 1\nSi\n1\nDirect\n0 0 0\n")
    parser = argparse.ArgumentParser()
    plan.add_vasp_plan_arguments(parser)
    args = parser.parse_args([
        "--run-root", str(tmp_path / "sample"), "--output", str(tmp_path / "plan.json"),
        "--poscar-pool-root", str(tmp_path / "pool"), "--incar-template", str(tmp_path / "INCAR"),
        "--pbs-template", str(tmp_path / "run.pbs"), *extra,
    ])
    return plan.run_vasp_plan(args)


@pytest.mark.parametrize("mode", ["smoke", "run", "override"])
def test_plan_respects_mode_roots_and_default_cap(tmp_path, roots, mode):
    smoke, run = roots
    extra = {"smoke": [], "run": ["--target-mode", "run"],
             "override": ["--target-root-15", str(tmp_path / "base")]}[mode]
    path = make_plan(tmp_path, *extra)
    data = json.loads(path.read_text())
    root = {"smoke": smoke, "run": run, "override": tmp_path / "base" / "smoke"}[mode]
    assert data["target_base_15"] == str(root / "sample")
    assert data["records_scanned"] == 3
    assert data["task_count"] == data["records_with_poscar"] == 2
    assert [task["frame_index_1based"] for task in data["tasks"]] == [1, 2]
    for task in data["tasks"]:
        assert Path(task["target_work_dir_15"]) == root / "sample" / task["task_name"]


@pytest.mark.parametrize("extra", [("--job-name", "../escape"), ("--target-root", "dir/../escape")])
def test_plan_rejects_traversal(tmp_path, roots, extra):
    with pytest.raises(ValueError, match="Invalid"):
        make_plan(tmp_path, *extra)


@pytest.fixture(params=[pbs_flow, vasp], ids=["grouped", "individual"])
def prepare(request, monkeypatch):
    module = request.param
    calls = []
    monkeypatch.setattr(module, "_ssh", lambda host, cmd: calls.append(cmd) or "")
    monkeypatch.setattr(module, "_scp_to_remote", lambda *args: pytest.fail("unexpected upload"))
    if module is pbs_flow:
        def copy_template(host, source, destination):
            calls.append(source)
            destination.write_text("NCORE = 1\n")

        monkeypatch.setattr(module, "_scp_from_remote", copy_template)
        monkeypatch.setattr(module, "_scp_to_remote", lambda src, host, dst: calls.append(dst))
        add = module.add_prepare_seq_pbs_arguments
        run = module.run_prepare_seq_pbs_from_manifest
    else:
        monkeypatch.setattr(module, "_remote_exists", lambda *args: True)
        monkeypatch.setattr(module, "_remote_json_load", lambda *args: {"status": "finished"})
        add = module.add_prepare_vasp_from_manifest_arguments
        run = module.run_prepare_vasp_from_manifest

    def invoke(path, *extra):
        parser = argparse.ArgumentParser()
        add(parser)
        run(parser.parse_args([
            "--manifest", str(path), "--remote-host", "mock", "--queue", "batch",
            "--nodes-expr", "1:ppn=1", "--walltime", "01:00:00", "--ncore", "1",
            "--mpirun-np", "1", *extra,
        ]))

    return invoke, calls


@pytest.mark.parametrize("mode", ["smoke", "run", "legacy", "override"])
def test_prepare_uses_configured_roots_not_manifest_paths(tmp_path, roots, prepare, mode):
    smoke, run = roots
    invoke, calls = prepare
    path = make_plan(tmp_path)
    data = json.loads(path.read_text())
    if mode == "legacy":
        data.pop("target_mode")
    elif mode == "run":
        data["target_mode"] = "run"
    data["target_base_15"] = str(run / "untrusted")
    for task in data["tasks"]:
        task["target_work_dir_15"] = str(run / "untrusted" / task["task_name"])
    path.write_text(json.dumps(data))
    extra = ["--target-root", str(run / "subset")] if mode == "override" else []
    invoke(path, *extra)
    result = json.loads(path.read_text())
    root = {"smoke": smoke, "run": run, "legacy": run, "override": run / "subset"}[mode]
    job = root / "sample"
    assert result["target_mode"] == ("smoke" if mode == "smoke" else "run")
    assert Path(result["target_base_15"]) == job
    assert all(job in Path(task["target_work_dir_15"]).parents for task in result["tasks"])
    assert any(str(job) in call for call in calls)
    assert all("untrusted" not in call for call in calls)
    if "step3_prepare" in result:
        assert result["step3_prepare"]["run_root_15"] == str(job)
        pbs_flow._assert_target_15(job, allow_smoke=True, allow_run=True)


@pytest.mark.parametrize("bad", ["mode", "sibling", "traversal"])
def test_prepare_rejects_unsafe_targets_before_remote_access(tmp_path, roots, prepare, bad):
    invoke, calls = prepare
    smoke, run = roots
    path = make_plan(tmp_path)
    extra = []
    if bad == "mode":
        data = json.loads(path.read_text())
        data["target_mode"] = "../run"
        path.write_text(json.dumps(data))
    elif bad == "sibling":
        extra = ["--target-root", str(smoke) + "_other"]
    else:
        extra = ["--target-root", str(run / ".." / smoke.name)]
    with pytest.raises(ValueError, match="target"):
        invoke(path, *extra)
    assert not calls
