"""Portable CLI, resource selection and non-destructive preparation checks."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from nnpgen.config import load_config
from nnpgen.dft import completed_to_dpdata, controller, pbs_flow, prepare_vasp_manifest, stage2
from nnpgen.md import postprocess
from nnpgen.train import finetune, sync


def _cli(*args, check=True):
    return subprocess.run(
        [sys.executable, "-m", "nnpgen", *map(str, args)],
        env={k: v for k, v in os.environ.items() if not k.startswith("NNPGEN_")},
        check=check, text=True, capture_output=True,
    )


def test_config_inherits_roots_and_respects_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("NNPGEN_PROJECT_ROOT", str(tmp_path / "inherited"))
    config = tmp_path / "project.toml"
    config.write_text("[paths]\nproject_root='project'\nrun_root='custom'\n[dft]\nvasp_root='/remote'\n")
    cfg = load_config(config, env={})
    assert cfg.plan_root == Path("project/plans")
    assert cfg.run_root == Path("custom")
    assert cfg.vasp_run_root == Path("/remote/run")
    assert cfg.vasp_pbs_template == Path("/remote/template/script/vasp.pbs")
    assert load_config(env={}).project_root == Path.cwd()
    for invalid in ("schema_version='future'", "[paths]\nprojcet_root='typo'"):
        config.write_text(invalid)
        with pytest.raises(ValueError):
            load_config(config)


def test_md_route_and_safe_dry_run(tmp_path):
    pytest.importorskip("ase")
    project = tmp_path / "sample project's data"
    project.mkdir()
    config = tmp_path / "job.toml"
    config.write_text(f'[paths]\nproject_root = "{project}"\n')
    source = tmp_path / "input.xyz"
    source.write_text('1\nLattice="3 0 0 0 3 0 0 0 3" pbc="T T T"\nFe 1 1 1\n')
    prefix = ["--config", config, "md"]
    common = ["--input", source, "--device", "cpu", "--job-name", "sample"]
    _cli(*prefix, "prepare", *common)
    run = project / "runs" / "sample"
    frame = next(run.glob("system_*/frame_*/frame_info.json"))
    before = frame.read_bytes()
    script = frame.parent / "run.sbatch"
    post = frame.parent / "post.sbatch"
    for path in (script, post):
        subprocess.run(["bash", "-n", path], check=True)
        text = path.read_text()
        assert "module load" not in text
        assert "CONDA_ENV=''" in text
        assert "#SBATCH --partition" not in text and "#SBATCH --qos" not in text
        assert "#SBATCH -t " not in text and "#SBATCH --gpus-per-node" not in text
    assert shlex.quote(str(frame.parent)) in script.read_text()
    assert "--pooled-poscar-path ''" in post.read_text()
    assert "--delete-initial false" in post.read_text()
    assert "--delete-trajectory false" in post.read_text()
    _cli(*prefix, "control", "--run-root", run, "--dry-run", "--continuous")
    _cli(*prefix, "submit-post", "--run-root", run, "--dry-run")
    assert frame.read_bytes() == before
    assert _cli(*prefix, "prepare", *common, "--force", "--input", project / "missing.xyz", check=False).returncode
    assert frame.read_bytes() == before
    _cli(*prefix, "status", "--run-root", run)
    _cli(*prefix, "submit", *common, "--job-name", "another", "--dry-run")
    assert (project / "runs/another/run_manifest.json").is_file()


def test_postprocess_preserves_inputs_and_requires_external_outputs(tmp_path):
    pytest.importorskip("ase")
    frame = tmp_path / "frame"
    frame.mkdir()
    source = '1\nLattice="3 0 0 0 3 0 0 0 3" pbc="T T T"\nFe 1 1 1\n'
    for name in ("initial.xyz", "final.xyz", "traj.xyz"):
        (frame / name).write_text(source)
    base = ["--frame-dir", str(frame), "--lightweight-poscar-only", "true"]
    parser = postprocess.build_parser()
    postprocess.run_post(parser.parse_args(base))
    for name in ("initial.xyz", "traj.xyz"):
        assert (frame / name).read_text() == source
    cleanup = base + ["--cleanup-frame-dir", "true", "--frame-record", str(tmp_path / "record.json")]
    with pytest.raises(ValueError):
        postprocess.run_post(parser.parse_args(cleanup + ["--pooled-poscar-path", str(frame / "copy")]))
    output = tmp_path / "pooled.vasp"
    postprocess.run_post(parser.parse_args(cleanup + ["--pooled-poscar-path", str(output)]))
    assert output.is_file() and (tmp_path / "record.json").is_file() and not frame.exists()


def test_stage2_uses_configured_run_directory(tmp_path, monkeypatch):
    base = tmp_path / "templates"
    run = tmp_path / "production"
    monkeypatch.setattr(stage2, "ALLOWED_15_ROOT", base)
    monkeypatch.setattr(stage2, "VASP15_RUN_ROOT", run)
    for root in (base, run):
        stage2._assert_under_15(str(root / "campaign"))
    for invalid in (tmp_path / "production-old", run / ".." / "other"):
        with pytest.raises(ValueError, match="outside configured"):
            stage2._assert_under_15(str(invalid))


def test_dft_elements_and_resource_settings(tmp_path, monkeypatch):
    poscar = tmp_path / "POSCAR"
    poscar.write_text("sample\n1\n1 0 0\n0 1 0\n0 0 1\nZn Fe\n1 1\nCartesian\n0 0 0\n0.5 0.5 0.5\n")
    for parse in (controller._parse_poscar_local, stage2._parse_poscar_local, pbs_flow._read_poscar_info_local):
        assert parse(poscar)["elements"] == ["Zn", "Fe"]
    monkeypatch.setattr(pbs_flow, "ELEMENT_ORDER", [])
    assert pbs_flow._build_typemap(["Zn", "Fe"]) == {"Fe": 0, "Zn": 1}
    monkeypatch.delenv("NNPGEN_VASP_MODULE", raising=False)
    path = str(tmp_path / "test job")
    scripts = [
        stage2._build_run_pbs("job", path, "batch", "node", 2, "01:00:00"),
        controller._build_run_pbs(path, "batch", "node", 2, "01:00:00", "job"),
        controller._build_run_slurm(path, "batch", 2, "01:00:00", "job", "", ""),
        prepare_vasp_manifest._build_run_pbs_text("job", path, "batch", "1:ppn=2", "01:00:00", 2),
    ]
    for script in scripts:
        assert shlex.quote(path) in script and "module load" not in script
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    monkeypatch.setenv("NNPGEN_VASP_MODULE", "vasp/site")
    assert "module load vasp/site" in pbs_flow._build_run_task_script("vasp", 2)
    parser = argparse.ArgumentParser()
    stage2.add_stage2_prepare_arguments(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--queue", "batch", "--ppn", "2", "--ncore", "1", "--walltime", "01:00:00"])


def test_conversion_dry_run_never_contacts_host_or_deletes_data(tmp_path, monkeypatch):
    state = tmp_path / "stage2_example/controller/controller_state.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"status_counts": {"total": 1, "finished": 1}, "run_root_remote": "/work/source"}))
    parser = argparse.ArgumentParser()
    completed_to_dpdata.add_stage2_completed_to_dpdata_arguments(parser)
    options = parser.parse_args([
        "--controller-run-root", str(tmp_path), "--output-root", "/work/output",
        "--skip-existing", "--dry-run", "--summary-path", str(tmp_path / "summary.json"),
    ])
    monkeypatch.setattr(completed_to_dpdata, "_ssh", lambda *_: pytest.fail("Unexpected SSH"))
    record = completed_to_dpdata.run_stage2_completed_to_dpdata(options)["results"][0]
    assert record["status"] == "dry_run" and "rm " not in record["run_cmd_15"]
    subprocess.run(["bash", "-n"], input=record["run_cmd_15"], text=True, check=True)


def test_finetune_custom_names_preview_and_overlap(tmp_path, monkeypatch):
    train = tmp_path / "train/odd name"
    test = tmp_path / "validation"
    for path in [train, test]:
        (path / "set.012").mkdir(parents=True)
    source = tmp_path / "template.json"
    source.write_text('{"training": {"numb_steps": 100}}')
    output = tmp_path / "out.json"
    cli = ["fill", "--input-json", str(source), "--train-root", str(train.parent),
           "--test-root", str(test), "--output-json", str(output)]
    monkeypatch.setattr(sys, "argv", cli + ["--dry-run"])
    finetune.main()
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", cli)
    finetune.main()
    assert json.loads(output.read_text())["training"]["training_data"]["systems"] == [str(train)]
    assert "systems" not in source.read_text()
    with pytest.raises(FileExistsError):
        finetune.main()
    monkeypatch.setattr(sys, "argv", cli + ["--test-root", str(train)])
    with pytest.raises(ValueError, match="share a system"):
        finetune.main()


def test_sync_preflight_and_delete_scope(tmp_path, monkeypatch, capsys):
    train, test, target = (tmp_path / name for name in ("a", "b", "target"))
    for path in (train, test):
        path.mkdir()
        (path / "type.raw").write_text("0")
    model = tmp_path / "model"
    model.touch()
    parser = sync.build_parser()
    base = ["--train-source", str(train), "--test-source", str(test), "--target-root", str(target),
            "--model", str(model), "--delete", "--dry-run"]
    monkeypatch.setattr(sync.subprocess, "run", lambda *_a, **_kw: pytest.fail("Unexpected transfer"))
    for flags in (["--target-root", "/"], ["--target-root", str(train)], ["--input-json", str(tmp_path / "missing")]):
        with pytest.raises((ValueError, FileNotFoundError)):
            sync.run(parser.parse_args(base + flags))
    assert capsys.readouterr().out == ""
    sync.run(parser.parse_args(base))
    logs = capsys.readouterr().out
    assert logs.count("--delete") == 2 and '"model_synced": false' in logs
    assert not target.exists()


def test_controller_retains_md_id_if_post_submission_fails(tmp_path, monkeypatch):
    from nnpgen.md import stage1_control

    info_path = tmp_path / "frame_info.json"
    info = {"status": "prepared", "lightweight_poscar_only": True}
    for name in ("run.sbatch", "post.sbatch"):
        (tmp_path / name).touch()

    def fake_submit(cmd, **kwargs):
        if "--dependency=afterok:111" in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        return subprocess.CompletedProcess(cmd, 0, "Submitted batch job 111\n")

    monkeypatch.setattr(stage1_control.subprocess, "run", fake_submit)
    with pytest.raises(subprocess.CalledProcessError):
        stage1_control._submit_one_frame(info_path, info, dry_run=False)
    actual = json.loads(info_path.read_text())
    assert actual["status"] == "submitted" and actual["job_id"] == "111"
    assert actual["post_job_id"] is None and actual["post_status"] == "not_submitted"


def test_prediction_custom_layout_and_atomic_output(tmp_path, monkeypatch):
    import types

    np = pytest.importorskip("numpy")
    from nnpgen.train import predict_poscar

    source = tmp_path / "input"
    model = tmp_path / "model"
    model.touch()
    output = tmp_path / "prediction"
    for label in ("Zn", "Fe"):
        sample = source / label
        sample.mkdir(parents=True)
        (sample / "POSCAR").write_text(
            f"sample\n1\n1 0 0\n0 1 0\n0 0 1\n{label}\n1\nCartesian\n0 0 0\n"
        )

    class FakeDeepPot:
        bad = True

        def __init__(self, _):
            pass

        def get_type_map(self):
            return ["Zn", "Fe"]

        def eval(self, coord, box, atype):
            energy = np.nan if self.bad and atype[0] == 0 else 0.0
            return np.array([energy]), np.zeros((1, 1, 3)), np.zeros((1, 9))

    fake = types.ModuleType("deepmd.infer")
    fake.DeepPot = FakeDeepPot
    monkeypatch.setitem(sys.modules, "deepmd.infer", fake)
    monkeypatch.setattr(predict_poscar, "ELEMENT_ORDER", [])
    parser = argparse.ArgumentParser()
    predict_poscar.add_predict_poscar_arguments(parser)
    args = parser.parse_args(["--input-root", str(source), "--frame-glob", "*", "--output-dir", str(output),
                              "--model", str(model), "--no-skip-dft-selected"])
    with pytest.raises(ValueError, match="Invalid prediction"):
        predict_poscar.run_predict_poscar(args)
    assert not output.exists()
    FakeDeepPot.bad = False
    summary = predict_poscar.run_predict_poscar(args)
    assert summary["output_type_map"] == ["Zn", "Fe"]
    assert summary["frames_converted"] == 2
    for group in summary["groups"]:
        assert Path(group["output_dir"]).parent == output
        assert (Path(group["output_dir"]) / "type_map.raw").read_text().split() == ["Zn", "Fe"]
    with pytest.raises(FileExistsError):
        predict_poscar.run_predict_poscar(args)


def test_pbs_prepare_requires_new_run_and_separates_stoichiometry(tmp_path, monkeypatch):
    import shutil

    target = tmp_path / "user's work" / "run"
    run = target / "sample"
    monkeypatch.setattr(pbs_flow, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(pbs_flow, "ALLOWED_15_ROOT", target.parent)
    monkeypatch.setattr(pbs_flow, "ALLOWED_15_RUN", target)
    monkeypatch.setattr(pbs_flow, "TEMPLATE_INCAR_15", tmp_path / "template")
    monkeypatch.setattr(pbs_flow, "TEMPLATE_POTCAR_ORG_15", tmp_path)
    (tmp_path / "template").write_text("NCORE = 1\n")
    for symbol in ("Fe", "Zn"):
        (tmp_path / f"POTCAR_{symbol}").write_text(symbol)

    # Run only the generated filesystem commands inside the pytest directory.
    def local_shell(host, command):
        assert host == "mock" and "qsub" not in command
        return subprocess.run(["bash", "-c", command], check=True, text=True, capture_output=True).stdout

    monkeypatch.setattr(pbs_flow, "_ssh", local_shell)
    monkeypatch.setattr(pbs_flow, "_scp_from_remote", lambda _, src, dst: shutil.copyfile(src, dst))
    monkeypatch.setattr(pbs_flow, "_scp_to_remote", lambda src, _, dst: shutil.copyfile(src, dst))
    tasks = []
    for idx, counts in enumerate(("1 3", "2 2", "1 3")):
        path = tmp_path / f"sample{idx}"
        path.write_text(f"sample\n1\n1 0 0\n0 1 0\n0 0 1\nFe Zn\n{counts}\n")
        tasks.append({"poscar_path_11": str(path)})
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps({"job_name": "sample", "tasks": tasks}))
    parser = argparse.ArgumentParser()
    pbs_flow.add_prepare_seq_pbs_arguments(parser)
    args = parser.parse_args([
        "--manifest", str(manifest), "--remote-host", "mock", "--target-root", str(target),
        "--ncore", "1", "--mpirun-np", "1", "--queue", "batch", "--nodes-expr", "1:ppn=1",
        "--walltime", "01:00:00", "--group-mode", "single",
    ])
    with pytest.raises(ValueError, match="Mixed compositions"):
        pbs_flow.run_prepare_seq_pbs_from_manifest(args)
    assert not run.exists()
    args.group_mode = "composition"
    pbs_flow.run_prepare_seq_pbs_from_manifest(args)
    groups = [json.loads(p.read_text()) for p in sorted(run.glob("group_*/group_info.json"))]
    assert [(g["atom_counts"], g["task_count"]) for g in groups] == [([1, 3], 2), ([2, 2], 1)]
    (run / "tag_finished").touch()
    with pytest.raises(subprocess.CalledProcessError):
        pbs_flow.run_prepare_seq_pbs_from_manifest(args)
    assert (run / "tag_finished").is_file()
    args.clean_target = True
    pbs_flow.run_prepare_seq_pbs_from_manifest(args)
    assert not (run / "tag_finished").exists()
    assert len(list(target.glob("sample.backup.*/run/tag_finished"))) == 1

    info = next(run.glob("group_*/task_*/task_info.json"))
    data = json.loads(info.read_text())
    data["status"] = "finished"
    data["atom_counts"] = [3, 1]  # Same total as the real POSCAR, different assignment.
    info.write_text(json.dumps(data))
    (info.parent / "OUTCAR").touch()
    options = argparse.Namespace(run_root_15=str(run), dataset_root_15=str(target / "dataset"),
                                 dataset_index_11=str(tmp_path / "index.json"), host_15="mock",
                                 cleanup_large=False)
    with pytest.raises(ValueError, match="POSCAR composition"):
        pbs_flow.run_convert_dataset(options)
    assert not (target / "dataset").exists()
    data["atom_counts"] = [int(n) for n in (info.parent / "POSCAR").read_text().splitlines()[6].split()]
    info.write_text(json.dumps(data))
    (info.parent / "OUTCAR").write_text(
        "VOLUME and BASIS-vectors are now\n---\ncutoff\nvolume\nvectors\n"
        "3 0 0\n0 3 0\n0 0 3\nTotal 1 2 3 4 5 6\nTOTAL-FORCE (eV/Angst)\n---\n"
        + "0 0 0 -0.5 0.25 0\n" * 4 + "---\nfree energy TOTEN = -3.25 eV\n"
    )
    options.remote_python = sys.executable
    index = json.loads(pbs_flow.run_convert_dataset(options).read_text())
    assert index["converted_groups"] == 1
    output = Path(index["items"][0]["dataset_group_dir_15"])
    assert len((output / "type.raw").read_text().split()) == 4
    assert (output / "set.000/energy.npy").is_file()
    assert (info.parent / "OUTCAR").is_file() and not list(run.glob("*/_dp_convert_*"))


def test_pbs_conversion_partitions_legacy_groups_and_rejects_ambiguous_counts():
    common = {"status": "finished", "group_name": "legacy", "elements_order": ["Fe", "Zn"], "natoms": 4}
    rows = [("", dict(common, atom_counts=counts)) for counts in ([1, 3], [2, 2], [1, 3])]
    units = pbs_flow._conversion_units(rows)
    assert [len(tasks) for tasks in units.values()] == [2, 1]
    assert all(len({tuple(t["atom_counts"]) for t in tasks}) == 1 for tasks in units.values())
    for invalid in (None, [3], [3, 2], [4, 0], [-1, 5], [1.5, 2.5], [True, 3]):
        with pytest.raises(ValueError, match="atom_counts"):
            pbs_flow._conversion_units([("", dict(common, atom_counts=invalid))])
