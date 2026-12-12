"""Run from outside the checkout with a fresh base or lmdb wheel install."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from nnpgen.cli import COMMANDS


def cli(*args, ok=True):
    result = subprocess.run([sys.executable, "-m", "nnpgen", *args], capture_output=True, text=True)
    assert (result.returncode == 0) == ok, (args, result.stderr)
    assert "Traceback" not in result.stderr, (args, result.stderr)
    return result


def main(mode):
    doctor = json.loads(cli("doctor", "--json").stdout)
    assert doctor["ok"]
    assert cli("--version").stdout.strip() == "nnpgen " + doctor["installed_version"]
    if mode == "base":
        checked = 0
        for domain, commands in COMMANDS.items():
            for command in commands:
                text = cli(domain, command, "--help").stdout
                assert "usage:" in text and "--help" in text, (domain, command, text)
                checked += 1
        failure = cli("doctor", "--require", "lmdb", "--json", ok=False)
        assert not json.loads(failure.stdout)["ok"]
        assert ".[lmdb]" in cli("demo", ok=False).stderr
        print(f"Base wheel passed {checked} command help checks and missing-extra diagnostics")
    elif mode == "lmdb":
        cli("doctor", "--require", "lmdb")
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "demo"
            result = json.loads(cli("demo", "--output", str(directory)).stdout)
            assert result["status"] == "PASS" and result["frames_compared"] == 4
            moved = directory.rename(directory.with_name("moved"))
            assert result["quality"] == result["overlap_check"] == "PASS"
            assert result["train_frames"] == result["test_frames"] == 2
            report = json.loads(cli("dataset", "verify-partition", "--index", str(moved / "index.json"),
                                    "--partition", str(moved / "partition")).stdout)
            assert report["verified"] and report["dataset_id"] == result["dataset_id"]
            result = json.loads(cli("dataset", "compare-npy-lmdb", "--manifest", str(moved / "systems.tsv"),
                                    "--lmdb", str(moved / "data.lmdb")).stdout)
            assert result["valid"] and not any(result["max_abs_difference"].values())
            print("LMDB wheel passed synthetic round trip and relocated comparison")
    else:
        raise SystemExit("expected base or lmdb")


if __name__ == "__main__":
    main(sys.argv[1])
