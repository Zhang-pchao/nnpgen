from pathlib import Path

import numpy as np

from nnpgen.dataset.split_train_test import _read_group_list, _save_group_split


def _make_group(root):
    group = root / 'group'
    set_dir = group / 'set.000'
    set_dir.mkdir(parents=True)
    (group / 'type.raw').write_text('0\n1\n')
    (group / 'type_map.raw').write_text('H\nO\n')
    np.save(set_dir / 'energy.npy', np.arange(10.0).reshape(10, 1))
    np.save(set_dir / 'box.npy', np.tile(np.eye(3).reshape(1, 9), (10, 1)))
    np.save(set_dir / 'coord.npy', np.zeros((10, 6)))
    np.save(set_dir / 'force.npy', np.zeros((10, 6)))
    return group, set_dir


def test_save_group_split_test_only(tmp_path):
    source_group, source_set = _make_group(tmp_path)
    train_root = tmp_path / 'train'
    test_root = tmp_path / 'test'

    row = _save_group_split(
        source_group,
        source_set,
        train_root / 'group',
        test_root / 'group',
        test_ratio=0.2,
        base_seed=11,
        write_train=False,
    )

    assert row['frames_total'] == 10
    assert row['frames_train'] == 8
    assert row['frames_test'] == 2
    assert not train_root.exists()
    assert np.load(test_root / 'group' / 'set.000' / 'energy.npy').shape == (2, 1)
    assert (test_root / 'group' / 'type_map.raw').read_text() == 'H\nO\n'


def test_read_group_list(tmp_path):
    group_list = tmp_path / 'groups.tsv'
    group_list.write_text('# comment\nsource/group\ttio2_hcl/1\n')
    rows = _read_group_list(group_list, tmp_path)
    assert rows == [(tmp_path / 'source/group', Path('tio2_hcl/1'))]


def test_multiset_raw_and_output_protection(tmp_path, monkeypatch):
    import shutil
    import pytest
    from nnpgen.dataset.split_train_test import main
    source = tmp_path / 'source'
    source.mkdir()
    group, first = _make_group(source)
    shutil.copytree(first, group / 'set.001')
    train, test = tmp_path / 'train', tmp_path / 'test'
    argv = ['split', '--local-source-root', str(source), '--train-root', str(train),
            '--test-root', str(test), '--summary-path', str(tmp_path/'summary.json'),
            '--test-ratio', '0.2']
    monkeypatch.setattr('sys.argv', argv)
    main()
    assert np.loadtxt(test/'group/energy.raw').shape == (4,)
    assert np.loadtxt(train/'group/energy.raw').shape == (16,)
    with pytest.raises(FileExistsError):
        main()
    assert np.loadtxt(test/'group/energy.raw').shape == (4,)


def test_source_output_overlap_refused(tmp_path, monkeypatch):
    import pytest
    from nnpgen.dataset.split_train_test import main
    _make_group(tmp_path)
    monkeypatch.setattr('sys.argv', ['split', '--local-source-root', str(tmp_path),
        '--test-root', str(tmp_path), '--train-root', str(tmp_path/'train'), '--clean-target'])
    with pytest.raises(ValueError, match='overlap'):
        main()
    assert (tmp_path/'group/set.000/energy.npy').exists()


def _cli_paths(tmp_path, source):
    return ["--source-root", str(source), "--train-root", str(tmp_path / "train"),
            "--test-root", str(tmp_path / "test"), "--summary-path", str(tmp_path / "summary.json"),
            "--test-ratio", "0.2"]


def test_single_system_dry_run_and_saved_indices(tmp_path, capsys):
    import json
    from nnpgen.dataset.split_train_test import main

    source, _ = _make_group(tmp_path)
    args = _cli_paths(tmp_path, source)
    main(args + ["--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert sorted(tmp_path.iterdir()) == [source]
    assert plan["totals"]["frames_test"] == 2
    main(args)
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert saved["groups"] == plan["groups"]
    train = np.load(tmp_path / "train/set.000/energy.npy").ravel().tolist()
    test = np.load(tmp_path / "test/set.000/energy.npy").ravel().tolist()
    assert test == plan["groups"][0]["test_indices"]
    assert sorted(train + test) == list(range(10))


def test_bad_arrays_leave_existing_output_in_place(tmp_path):
    import shutil
    import pytest
    from nnpgen.dataset.split_train_test import main

    group, first = _make_group(tmp_path)
    shutil.copytree(first, group / "set.001")
    target = tmp_path / "train"
    target.mkdir()
    (target / "original").write_text("preserve")
    args = _cli_paths(tmp_path, group) + ["--clean-target"]
    np.save(first / "virial.npy", np.ones((10, 9)))
    with pytest.raises(ValueError, match="inconsistent NPY fields"):
        main(args)
    (first / "virial.npy").unlink()
    np.save(first / "atom_pref.npy", np.ones((10, 2)))
    with pytest.raises(ValueError, match="atom_pref"):
        main(args)
    (first / "atom_pref.npy").unlink()
    np.save(first / "force.npy", np.ones((10, 3)))
    with pytest.raises(ValueError, match="mismatch"):
        main(args)
    assert (target / "original").read_text() == "preserve"
    assert not (tmp_path / "test").exists()
    assert not (tmp_path / "summary.json").exists()


def test_overlap_checks_cover_summary_and_group_lists(tmp_path):
    import pytest
    from nnpgen.dataset.split_train_test import main

    group, first = _make_group(tmp_path)
    args = _cli_paths(tmp_path, group) + ["--clean-target"]
    before = (first / "energy.npy").read_bytes()
    with pytest.raises(ValueError, match="overlap"):
        main(args + ["--summary-path", str(first / "energy.npy")])
    assert (first / "energy.npy").read_bytes() == before
    listing = tmp_path / "selection.tsv"
    listing.write_text(".\tfirst\n.\tsecond\n")
    with pytest.raises(ValueError, match="duplicate source"):
        main(args + ["--group-list", str(listing)])
    with pytest.raises(ValueError, match="overlap"):
        main(args + ["--group-list", str(listing), "--summary-path", str(listing)])
    assert not (tmp_path / "train").exists()


def test_failed_promotion_restores_all_outputs_and_success_retains_backups(tmp_path, monkeypatch):
    import json
    import pytest
    from nnpgen.dataset.split_train_test import main

    group, _ = _make_group(tmp_path)
    args = _cli_paths(tmp_path, group)
    main(args)
    summary = tmp_path / "summary.json"
    original = summary.read_bytes()
    for side in ("train", "test"):
        (tmp_path / side / "evidence.txt").write_text("retain " + side)

    rename = Path.rename

    def fail_summary(path, target):
        if path.name == "result" and target == summary:
            raise OSError("simulated final rename failure")
        return rename(path, target)

    with monkeypatch.context() as context:
        context.setattr(Path, "rename", fail_summary)
        with pytest.raises(OSError, match="simulated"):
            main(args + ["--clean-target"])
    assert summary.read_bytes() == original
    for side in ("train", "test"):
        assert (tmp_path / side / "evidence.txt").read_text() == "retain " + side
    assert not list(tmp_path.glob(".nnpgen-split-*"))
    assert not list(tmp_path.glob("*.backup-*"))

    main(args + ["--clean-target"])
    backups = json.loads(summary.read_text())["backups"]
    assert Path(backups[str(summary)]).read_bytes() == original
    for side in ("train", "test"):
        assert (Path(backups[str(tmp_path / side)]) / "evidence.txt").read_text() == "retain " + side


def test_sync_refuses_existing_cache_and_dry_run_before_network(tmp_path, monkeypatch):
    import pytest
    from nnpgen.dataset import split_train_test as split

    def unexpected(*args, **kwargs):
        pytest.fail("network access attempted")

    monkeypatch.setattr(split.subprocess, "run", unexpected)
    group, _ = _make_group(tmp_path)
    args = _cli_paths(tmp_path, group) + ["--sync-source", "--remote-host", "example", "--remote-root", "/source"]
    with pytest.raises(ValueError, match="local input"):
        split.main(args + ["--dry-run"])
    with pytest.raises(FileExistsError, match="fresh cache"):
        split.main(args)
