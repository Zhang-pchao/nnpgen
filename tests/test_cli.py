import subprocess
import sys


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "nnpgen", *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_top_level_help():
    result = run_cli("--help")
    assert "nnpgen [--config CONFIG]" in result.stdout
    assert "md" in result.stdout
    assert "dft" in result.stdout


def test_domain_help_is_lightweight():
    for domain in ["md", "dft", "dataset", "geo", "train", "monitor"]:
        result = run_cli(domain, "--help")
        assert f"nnpgen {domain}" in result.stdout
        assert "commands:" in result.stdout


def test_new_generic_commands_are_listed():
    result = run_cli("dft", "--help")
    assert "archive" in result.stdout
    assert "recover" in result.stdout
    result = run_cli("monitor", "--help")
    assert "summary" in result.stdout
    assert "schedulers" in result.stdout
    result = run_cli("dataset", "--help")
    assert "validate-dpdata" in result.stdout
    assert "inspect" in result.stdout
    assert "build-manifest" in result.stdout
    assert "convert-npy-to-lmdb" in result.stdout
    assert "validate-lmdb" in result.stdout
    assert "compare-npy-lmdb" in result.stdout
    result = run_cli("train", "--help")
    assert "dp-test" in result.stdout
    assert "benchmark-predict" in result.stdout


def test_deepmd_benchmark_help_is_available_without_loading_a_model():
    result = run_cli("train", "dp-test", "--help")
    assert "usage: nnpgen train dp-test" in result.stdout
    assert "--pt-expt" in result.stdout
    assert "--numb-test" in result.stdout
    result = run_cli("train", "benchmark-predict", "--help")
    assert "usage: nnpgen train benchmark-predict" in result.stdout
    assert "--chunk-atoms" in result.stdout
    assert "--manifest" in result.stdout


def test_version_doctor_and_demo(tmp_path):
    import json
    from nnpgen import __version__

    assert run_cli("--version").stdout.strip() == f"nnpgen {__version__}"
    report = json.loads(run_cli("doctor", "--json", "--require", "lmdb").stdout)
    assert report["ok"] and report["runtime_version"] == report["installed_version"]
    output = tmp_path / "example"
    result = json.loads(run_cli("demo", "--output", str(output)).stdout)
    assert result["synthetic"] and result["status"] == "PASS"
    assert result["frames_compared"] == result["frames_checked"] == result["frames"] == 4
    assert not any(result["max_abs_difference"].values())
    assert str(tmp_path) not in (output / "systems.tsv").read_text()
    refusal = subprocess.run([sys.executable, "-m", "nnpgen", "demo", "--output", str(output)],
                             capture_output=True, text=True)
    assert refusal.returncode and "Traceback" not in refusal.stderr


def test_doctor_detects_stale_metadata_or_requested_missing_extra(monkeypatch):
    from nnpgen import doctor, __version__

    monkeypatch.setattr(doctor.metadata, "version", lambda _: "0.0")
    assert not doctor.diagnose()["ok"]
    monkeypatch.setattr(doctor.metadata, "version", lambda _: __version__)
    monkeypatch.setattr(doctor.util, "find_spec", lambda _: None)
    assert doctor.diagnose()["ok"]
    refused = doctor.diagnose(["lmdb"])
    assert not refused["ok"] and ".[lmdb]" in refused["problems"][0]


def test_watchdog_has_no_implicit_restart_or_stop(tmp_path):
    import json
    import pytest
    from nnpgen.monitor.watchdog import load_config, pid_alive

    path = tmp_path / "watchdog.json"
    with pytest.raises(ValueError, match="no controllers"):
        load_config(path)
    path.write_text(json.dumps({"stage1_controllers": [{"name": "demo"}]}))
    config = load_config(path)
    assert not config["auto_restart"] and not config["stop_controllers_when_all_complete"]
    assert not pid_alive(-1)
    path.write_text(json.dumps({"stage1_controllers": [{}], "auto_restart": "false"}))
    with pytest.raises(ValueError, match="boolean"):
        load_config(path)
