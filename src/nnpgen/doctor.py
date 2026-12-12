"""Local installation discovery without importing optional numerical backends."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from importlib import metadata, util

from . import __version__


CAPABILITIES = {
    "dataset": ("numpy",),
    "lmdb": ("numpy", "lmdb", "msgpack"),
    "analysis": ("numpy", "ase", "scipy"),
    "plot": ("numpy", "matplotlib"),
    "geo": ("numpy", "ase", "scipy"),
    "md": ("numpy", "ase", "mace"),
    "deepmd": ("numpy", "deepmd"),
}
EXECUTABLES = ("dp", "packmol", "rsync", "ssh", "sbatch", "qsub")


def install_hint(extra: str) -> str:
    return (
        f"Install the '{extra}' extra from the project directory with "
        f"python -m pip install '.[{extra}]' or use the matching wheel with [{extra}]."
    )


def diagnose(required=()):
    try:
        installed = metadata.version("nnpgen")
    except metadata.PackageNotFoundError:
        installed = None
    problems = []
    if installed != __version__:
        problems.append("Distribution and runtime versions differ. Reinstall in this interpreter.")
    capabilities = {}
    for name, modules in CAPABILITIES.items():
        missing = [module for module in modules if util.find_spec(module) is None]
        capabilities[name] = {"available": not missing, "missing": missing}
        if missing and name in required:
            problems.append(f"Missing {', '.join(missing)}. {install_hint(name)}")
    return {
        "schema": "nnpgen.doctor.v1",
        "ok": not problems,
        "python": platform.python_version(),
        "interpreter": sys.executable,
        "runtime_version": __version__,
        "installed_version": installed,
        "capabilities": capabilities,
        "executables": {name: bool(shutil.which(name)) for name in EXECUTABLES},
        "problems": problems,
    }


def main(argv):
    parser = argparse.ArgumentParser(
        prog="nnpgen doctor",
        description="Check installed versions, optional modules and commands on PATH. "
                    "This does not import backends, test hardware or contact any services.",
    )
    parser.add_argument("--json", action="store_true", help="Write a machine-readable report.")
    parser.add_argument("--require", choices=sorted(CAPABILITIES), action="append", default=[],
                        help="Fail if this extra has missing modules. Repeat for multiple extras.")
    args = parser.parse_args(argv)
    report = diagnose(args.require)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"Python {report['python']} ({report['interpreter']})")
        print(f"nnpgen {__version__} (installed distribution {report['installed_version']})")
        print("Optional modules (discovery only)")
        for name, check in report["capabilities"].items():
            status = "found" if check["available"] else "missing " + ", ".join(check["missing"])
            print(f"  {name:10} {status}")
        print("Commands on PATH:", ", ".join(k for k, v in report["executables"].items() if v) or "none")
        for problem in report["problems"]:
            print(problem, file=sys.stderr)
    if not report["ok"]:
        raise SystemExit(1)
