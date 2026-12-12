"""Portable, opt-in shell and Slurm replay for the slab builders."""

import argparse
import os
import re
import shlex
from pathlib import Path


def output_prefix(value):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*", value):
        raise argparse.ArgumentTypeError("use a filename stem with letters, digits, underscores, dots, + or -")
    return value


def _slurm_time(value):
    if not re.fullmatch(r"(?:[0-9]+-)?[0-9]+(?::[0-9]{1,2}){0,2}", value):
        raise argparse.ArgumentTypeError("expected a Slurm duration such as minutes or days-hours:minutes:seconds")
    return value


def add_script_arguments(parser):
    group = parser.add_argument_group("Optional replay scripts")
    group.add_argument("--write-run-scripts", action="store_true", help="Write local and Slurm scripts without submitting.")
    group.add_argument("--run-script-dir", type=Path, help="Local script directory (default: output directory).")
    group.add_argument("--slurm-script-dir", type=Path, help="Slurm script directory (default: output directory).")
    group.add_argument("--log-dir", type=Path, help="Build and scheduler log directory (default: output directory).")
    group.add_argument("--conda-env", default=os.environ.get("NNPGEN_CONDA_ENV", ""),
                       help="Optional Conda name or path for conda run. Otherwise use Python on PATH.")
    group.add_argument("--repo-root", type=Path, help="Optional checkout to prepend to PYTHONPATH via its src directory.")
    group.add_argument("--slurm-time", type=_slurm_time, help="Optional Slurm time limit. Omit to set it at submission.")


def _builder_args(args):
    # Serialize parsed values so aliases, --flag=value, and calls without argv
    # all replay the same build. Omit script options to prevent self-rewriting.
    script_only = {"write_run_scripts", "run_script_dir", "slurm_script_dir", "log_dir",
                   "conda_env", "repo_root", "slurm_time"}
    for name, value in vars(args).items():
        if name in script_only or value is None or value is False:
            continue
        flag = "--" + name.replace("_", "-")
        if isinstance(value, Path) or (name == "packmol_bin" and "/" in str(value)):
            value = Path(value).absolute()
        yield flag if value is True else f"{flag}={value}"


def _locations(args):
    prefix = output_prefix(args.output_prefix)
    run_dir = (args.run_script_dir or args.output_dir).resolve()
    slurm_dir = (args.slurm_script_dir or args.output_dir).resolve()
    log_dir = (args.log_dir or args.output_dir).resolve()
    if any(c in str(log_dir) for c in "\r\n"):
        raise ValueError("Slurm log paths must be single-line")
    return run_dir / f"run_{prefix}.sh", slurm_dir / f"submit_{prefix}.sbatch", log_dir


def check_outputs(args):
    """Reject unsafe prefixes, input collisions and script replacement before the build."""
    prefix = output_prefix(args.output_prefix)
    for suffix in ("xyz", "POSCAR", "atomic.data", "summary.json", "validation.csv", "packmol_scratch"):
        path = args.output_dir / f"{prefix}.{suffix}"
        if path.is_symlink() or path.resolve() == args.source_slab.resolve():
            raise ValueError(f"Unsafe output path: {path}")
    if args.write_run_scripts:
        run, slurm, _ = _locations(args)
        for path in (run, slurm):
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Script exists: {path}. Choose a new name or run the existing script.")


def write_builder_scripts(args, builder):
    run, slurm, log_dir = _locations(args)
    for directory in (run.parent, slurm.parent, log_dir):
        directory.mkdir(parents=True, exist_ok=True)
    env = []
    if args.conda_env:
        target = str(args.conda_env)
        selector = ["-p", str(Path(target).absolute())] if "/" in target else ["-n", target]
        env = ["conda", "run", "--no-capture-output", *selector]
    command = shlex.join([*env, "python", "-m", "nnpgen", "geo", builder, *_builder_args(args)])
    lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
    if args.repo_root is not None:
        src = shlex.quote(str(args.repo_root.resolve() / "src"))
        lines.append(f'export PYTHONPATH={src}"${{PYTHONPATH:+:$PYTHONPATH}}"')
    log = shlex.quote(str(log_dir / f"{args.output_prefix}.build.log"))
    lines += [f"cd -- {shlex.quote(str(args.output_dir.resolve()))}", f"{command} 2>&1 | tee -- {log}"]

    # Slurm directives are parsed separately from Bash commands. Escape the
    # directory's percent signs before introducing the job id placeholder.
    directory = str(log_dir).replace("%", "%%").replace("\\", "\\\\").replace('"', '\\"')
    submit = ["#!/usr/bin/env bash", "#SBATCH -N 1", "#SBATCH -n 1",
              f"#SBATCH --job-name={args.output_prefix[:32]}",
              f'#SBATCH --output="{directory}/{args.output_prefix}.slurm-%j.out"']
    if args.slurm_time:
        submit.append(f"#SBATCH --time={_slurm_time(args.slurm_time)}")
    submit += ["set -euo pipefail", f"exec bash {shlex.quote(str(run))}"]

    written = []
    try:
        for path, text in ((run, lines), (slurm, submit)):
            with path.open("x", encoding="utf-8") as handle:
                written.append(path)
                handle.write("\n".join(text) + "\n")
            path.chmod(0o755)
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise
