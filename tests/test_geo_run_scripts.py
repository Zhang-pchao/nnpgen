"""Offline script generation and replay for both slab builders."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest
from ase import Atoms
from ase.io import write

from nnpgen.geo import sio2_nanobubble, sio2_nanodroplet


@pytest.fixture(params=[sio2_nanobubble, sio2_nanodroplet])
def builder(request):
    return request.param


def _options():
    return ["--source-slab=slab model.xyz", "--output-dir", "build dir", "--template-dir", "input templates",
            "--estimate-only", "--write-run-scripts", "--output-prefix", "case-a", "--h2o-count", "7",
            "--packmol-bin", "./tools/packing program"]


def test_replay_from_another_directory_uses_existing_python_and_preserves_inputs(tmp_path, builder, monkeypatch):
    work = tmp_path / "input project's data"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("NNPGEN_CONDA_ENV", raising=False)
    write("slab model.xyz", Atoms("SiO", positions=[[0, 0, 0], [1, 1, 1]], cell=[90, 90, 80], pbc=True),
          format="extxyz")
    builder.main(_options())
    out = work / "build dir"
    run, submit = out / "run_case-a.sh", out / "submit_case-a.sbatch"
    text = run.read_text()
    assert "module load" not in text and "conda" not in text and "PYTHONPATH" not in text
    assert "--write-run-scripts" not in text and "--time" not in submit.read_text()
    assert "#SBATCH -t " not in submit.read_text()
    assert "--packmol-bin=" + str(work / "tools/packing program") in shlex.split(text)
    report = out / "case-a.summary.json"
    first = json.loads(report.read_text())
    assert first["success"] and first["requested_counts"]["H2O"] == 7
    with pytest.raises(FileExistsError, match="Script exists"):
        builder.main(_options())
    report.unlink()

    # Run the wrapper with Bash only. No scheduler, external packing or simulation.
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    env["PYTHONPATH"] = str(Path(builder.__file__).resolve().parents[2])
    subprocess.run(["bash", str(submit)], env=env, cwd=tmp_path, check=True, capture_output=True, text=True)
    assert json.loads(report.read_text()) == first
    assert (out / "case-a.build.log").is_file() and run.read_text() == text
    assert not (tmp_path / "build dir").exists()


def test_optional_replay_overrides_are_explicit_and_quoted(tmp_path, builder, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = builder.parse_args(_options() + ["--conda-env", "compute", "--repo-root", "source checkout",
                                           "--slurm-time", "1-10:30:00", "--log-dir", "logs 100%"])
    builder.write_run_scripts(args, [])
    run = tmp_path / "build dir/run_case-a.sh"
    submit = tmp_path / "build dir/submit_case-a.sbatch"
    assert "conda run --no-capture-output -n compute python" in run.read_text()
    assert str(tmp_path / "source checkout/src") in run.read_text()
    assert "${PYTHONPATH:+:$PYTHONPATH}" in run.read_text()
    assert "#SBATCH --time=1-10:30:00" in submit.read_text()
    assert "logs 100%%/case-a.slurm-%j.out" in submit.read_text()
    for script in (run, submit):
        subprocess.run(["bash", "-n", str(script)], check=True)


def test_refuse_unsafe_prefixes_and_slurm_lines_before_writes(tmp_path, builder, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for extra in (["--output-prefix", "../escape"], ["--output-prefix", "name\n#SBATCH -n 9"],
                  ["--slurm-time", "10\n#SBATCH -n 9"]):
        with pytest.raises(SystemExit):
            builder.main(_options() + extra)
    with pytest.raises(ValueError, match="single-line"):
        builder.main(_options() + ["--log-dir", "logs\nunexpected"])
    assert not list(tmp_path.iterdir())
