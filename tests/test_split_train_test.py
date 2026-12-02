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
