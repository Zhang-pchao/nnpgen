"""Offline checks for named DFT targets and failure reporting."""

import json
import subprocess

import pytest

from nnpgen import cli
from nnpgen.dft import archive, recovery


@pytest.mark.parametrize("names", [("one",), ("one", "two")])
def test_unknown_target_cannot_be_reassigned(names, monkeypatch, tmp_path):
    entry = dict(system="s", frame="f", target="other", status="running", job_id="42")
    manifest = {"entries": [entry.copy()]}
    states = {name: {} for name in names}
    jobs = {name: {"ids": set(), "names": set()} for name in names}
    report = recovery.recover_manifest_entries(manifest, states, jobs, allow_lost_targets={"other"})
    assert report["entries"] == manifest["entries"] == [entry]
    assert report["recovery_plan"]["unresolved"] == [
        {"system": "s", "frame": "f", "target": "other", "reason": "unknown_target"}
    ]

    # An identically named frame on a configured target does not belong to this entry.
    targets = [archive.RemoteTarget(name, f"{name}.example", "/work") for name in names]
    states["one"] = archive.parse_scan_rows(
        "s\tf\tsuccess\tfinished\t1\t0\t1\t1\t1\t1\t0\t0\ts/f\n", "one"
    )
    monkeypatch.setattr(archive, "scan_target", lambda target: states[target.name])
    report = archive.archive_manifest(manifest, targets, tmp_path, dry_run=True)
    assert report["summary"]["successful_frames"] == 0
    assert report["systems"]["s"]["pending"] == [
        {"frame": "f", "target": "other", "reason": "unknown_target"}
    ]


def test_implicit_target_requires_one_remote():
    entry = dict(system="s", frame="f", status="submitted", job_id="42")
    states = {"one": {("s", "f"): {"result": "success"}}}
    jobs = {"one": {"ids": set(), "names": set()}}
    manifest = {"records": [entry]}
    assert recovery.recover_manifest_entries(manifest, states, jobs)["records"][0]["status"] == "finished"
    ambiguous = recovery.recover_manifest_entries(manifest, {**states, "two": {}}, jobs)
    assert ambiguous["records"] == [entry]
    assert ambiguous["recovery_summary"]["unresolved"] == 1


@pytest.mark.parametrize("backend", ["pbs", "slurm"])
def test_scheduler_failure_blocks_apply(backend, monkeypatch, tmp_path):
    def failed_query(command, **kwargs):
        assert "|| true" not in command[-1]
        assert kwargs["check"]
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(recovery, "scan_target", lambda _: {})
    monkeypatch.setattr(recovery.subprocess, "run", failed_query)
    path = tmp_path / "manifest.json"
    entry = dict(system="s", frame="f", remote_target="one", status="running", job_id="42")
    original = json.dumps({"entries": [entry]})
    path.write_text(original)
    report = tmp_path / "recovery.json"
    with pytest.raises(SystemExit, match="unresolved"):
        cli.main(["dft", "recover", "--remote", "one=one.example:/work", "--manifest", str(path),
                  "--backend", f"one={backend}", "--apply", "--report", str(report)])
    assert path.read_text() == original
    result = json.loads(report.read_text())
    assert not result["applied"]
    assert result["entries"] == [entry]
    assert result["recovery_plan"]["unresolved"][0]["reason"] == "target_unavailable"


@pytest.mark.parametrize("extra", [
    ["--remote", "one=two.example:/work"],
    ["--backend", "one=pbs", "--backend", "one=slurm"],
    ["--backend", "other=slurm"],
    ["--allow-lost-target", "other"],
])
def test_invalid_target_options_rejected_before_scan(extra, monkeypatch, tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text('{"entries":[]}')
    monkeypatch.setattr(recovery, "scan_target", lambda _: pytest.fail("unexpected scan"))
    with pytest.raises(SystemExit, match="target"):
        cli.main(["dft", "recover", "--manifest", str(path), "--remote", "one=one.example:/work", *extra])


def test_archive_conversion_failure_has_nonzero_exit_and_report(monkeypatch, tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text('{"entries":[]}')
    monkeypatch.setattr(archive, "archive_manifest", lambda *a, **kw: {
        "summary": {"staged_frames": 1}, "staging_root": str(tmp_path / "staged")
    })
    # A conflicting destination fails before launching the external converter.
    with pytest.raises(SystemExit, match="dataset-root must differ"):
        cli.main(["dft", "archive", "--remote", "one=one.example:/work", "--manifest", str(path),
                  "--convert", "--output-root", str(tmp_path), "--dataset-root", str(tmp_path),
                  "--report-name", "install.json"])
    assert json.loads((tmp_path / "install.json").read_text())["conversion"]["status"] == "failed"


def test_mixed_targets_block_all_updates_and_protect_manifest(monkeypatch, tmp_path):
    path = tmp_path / "manifest.json"
    first = dict(system="s", frame="f1", target="one", status="running", job_id="42")
    second = dict(system="s", frame="f2", target_server_label="two", status="submitted", job_id="43")
    original = json.dumps({"entries": [first, second]})
    path.write_text(original)
    monkeypatch.setattr(recovery, "scan_target", lambda _: {})
    monkeypatch.setattr(recovery, "query_active_jobs", lambda *_: {"ids": set(), "names": set()})
    args = ["dft", "recover", "--manifest", str(path), "--remote", "one=one.example:/work"]
    with pytest.raises(SystemExit, match="must differ"):
        cli.main([*args, "--report", str(path)])
    with pytest.raises(SystemExit, match="unresolved"):
        cli.main([*args, "--apply"])
    assert path.read_text() == original
    plan = json.loads((tmp_path / "manifest_recovery_report.json").read_text())
    assert plan["applied"] is False
    assert plan["recovery_summary"]["recovered_for_resubmit"] == 1
    assert plan["entries"][1] == second
    cli.main([*args, "--remote", "two=two.example:/work", "--apply"])
    applied = json.loads(path.read_text())
    assert applied["applied"] is True
    assert applied["recovery_summary"]["recovered_for_resubmit"] == 2


def test_failed_scan_is_not_an_empty_remote(tmp_path):
    result = subprocess.run(["bash", "-s", "--", str(tmp_path / "missing")],
                            input=archive.REMOTE_SCAN_SCRIPT, text=True, capture_output=True)
    assert result.returncode != 0
