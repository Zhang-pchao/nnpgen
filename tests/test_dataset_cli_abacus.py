import subprocess
import sys


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "nnpgen", *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_abacus_dataset_commands_are_listed_and_have_lightweight_help():
    domain = _run_cli("dataset", "--help")
    assert "abacus-to-dpdata" in domain.stdout
    assert "compare-labels" in domain.stdout

    convert = _run_cli("dataset", "abacus-to-dpdata", "--help")
    assert "--require-all-converged" in convert.stdout
    assert "--atom-order-name" in convert.stdout

    compare = _run_cli("dataset", "compare-labels", "--help")
    assert "--reference-root" in compare.stdout
    assert "--prediction-root" in compare.stdout
    assert "--plot" in compare.stdout
