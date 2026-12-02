#!/usr/bin/env python3
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..config import DEFAULT_REMOTE_HOST, RUN_ROOT


def _now():
    return datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')


def _run(cmd):
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)


def _stable_int(s):
    h = hashlib.md5(str(s).encode('utf-8')).hexdigest()[:8]
    return int(h, 16)


def _ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def _write_raw(path, arr):
    _ensure_dir(Path(path).parent)
    np.savetxt(str(path), arr)


def _copy_if_exists(src, dst):
    sp = Path(src)
    if sp.exists():
        _ensure_dir(Path(dst).parent)
        shutil.copy2(str(sp), str(dst))


def _split_indices(n, ratio, seed):
    if n <= 1:
        return np.arange(n, dtype=int), np.array([], dtype=int)

    n_test = int(round(n * ratio))
    if n_test < 1:
        n_test = 1
    if n_test >= n:
        n_test = n - 1

    idx = np.arange(n, dtype=int)
    rng = np.random.RandomState(int(seed) % (2 ** 32 - 1))
    rng.shuffle(idx)
    test_idx = np.sort(idx[:n_test])
    train_idx = np.sort(idx[n_test:])
    return train_idx, test_idx


def _save_group_split(
    src_group_root,
    src_set_dir,
    train_group_root,
    test_group_root,
    test_ratio,
    base_seed,
    write_train=True,
    seed_key=None,
):
    energy = np.load(str(src_set_dir / 'energy.npy'))
    box = np.load(str(src_set_dir / 'box.npy'))
    coord = np.load(str(src_set_dir / 'coord.npy'))
    force = np.load(str(src_set_dir / 'force.npy'))
    virial_path = src_set_dir / 'virial.npy'
    virial = np.load(str(virial_path)) if virial_path.exists() else None

    n = int(energy.shape[0])
    if n < 2:
        raise ValueError('each source set needs at least two frames for train/test splitting')
    arrays = [energy, box, coord, force] + ([] if virial is None else [virial])
    if any(a.shape[0] != n or not np.isfinite(a).all() for a in arrays):
        raise ValueError('all labels and geometry must have matching frame counts and finite values')
    group_key = str(seed_key if seed_key is not None else Path(src_group_root).name)
    seed = int(base_seed) + _stable_int(group_key)
    train_idx, test_idx = _split_indices(n, float(test_ratio), seed)

    test_set = Path(test_group_root) / src_set_dir.name
    _ensure_dir(test_set)

    # Write npy subsets
    if write_train:
        train_set = Path(train_group_root) / src_set_dir.name
        _ensure_dir(train_set)
        np.save(str(train_set / 'energy.npy'), energy[train_idx])
        np.save(str(train_set / 'box.npy'), box[train_idx])
        np.save(str(train_set / 'coord.npy'), coord[train_idx])
        np.save(str(train_set / 'force.npy'), force[train_idx])
        if virial is not None:
            np.save(str(train_set / 'virial.npy'), virial[train_idx])

    np.save(str(test_set / 'energy.npy'), energy[test_idx])
    np.save(str(test_set / 'box.npy'), box[test_idx])
    np.save(str(test_set / 'coord.npy'), coord[test_idx])
    np.save(str(test_set / 'force.npy'), force[test_idx])
    if virial is not None:
        np.save(str(test_set / 'virial.npy'), virial[test_idx])

    # RAW arrays are assembled across all emitted sets by the caller.
    # Copy atom type metadata
    if write_train:
        _copy_if_exists(Path(src_group_root) / 'type.raw', Path(train_group_root) / 'type.raw')
        _copy_if_exists(Path(src_group_root) / 'type_map.raw', Path(train_group_root) / 'type_map.raw')
    _copy_if_exists(Path(src_group_root) / 'type.raw', Path(test_group_root) / 'type.raw')
    _copy_if_exists(Path(src_group_root) / 'type_map.raw', Path(test_group_root) / 'type_map.raw')

    return {
        'group': str(src_group_root),
        'set_dir': str(src_set_dir),
        'frames_total': n,
        'frames_train': int(len(train_idx)),
        'frames_test': int(len(test_idx)),
        'seed': int(seed),
    }


def _list_dataset_dirs(local_source_root):
    root = Path(local_source_root)
    ds = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        if p.name.startswith('_'):
            continue
        ds.append(p)
    return ds


def _list_set_dirs(dataset_dir):
    return sorted(dataset_dir.glob('**/set.*'))


def _read_group_list(group_list_path, local_source_root):
    """Read ``source_group<TAB>output_relative_group`` selections."""
    rows = []
    for raw_line in Path(group_list_path).read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        fields = line.split('\t', 1)
        source = Path(fields[0].strip())
        if not source.is_absolute():
            source = Path(local_source_root) / source
        output = Path(fields[1].strip()) if len(fields) == 2 else Path(source.name)
        if output.is_absolute() or '..' in output.parts:
            raise ValueError('group-list output path must be relative: {0}'.format(output))
        rows.append((source, output))
    return rows


def main():
    ap = argparse.ArgumentParser(description='Split Deep Potential datasets into train/test roots')
    ap.add_argument('--remote-host', default=DEFAULT_REMOTE_HOST)
    ap.add_argument('--remote-root', default='')
    ap.add_argument('--local-source-root', default=str(RUN_ROOT / 'dp_source_cache'))
    ap.add_argument('--train-root', default=str(RUN_ROOT / 'dp_train_data'))
    ap.add_argument('--test-root', default=str(RUN_ROOT / 'dp_test_data'))
    ap.add_argument('--test-ratio', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--sync-source', action='store_true', default=False)
    ap.add_argument('--no-sync-source', dest='sync_source', action='store_false')
    ap.add_argument('--clean-target', action='store_true', default=False)
    ap.add_argument('--no-clean-target', dest='clean_target', action='store_false')
    ap.add_argument('--group-list', default='', help='TSV of source group and relative output group')
    ap.add_argument('--test-only', action='store_true', help='Write only the test side; do not create train subsets')
    ap.add_argument('--summary-path', default=str(RUN_ROOT / 'dp_train_test_split_summary.json'))
    args = ap.parse_args()

    if args.test_ratio <= 0 or args.test_ratio >= 1:
        raise ValueError('test-ratio must be between 0 and 1')

    local_source_root = Path(args.local_source_root)
    train_root = Path(args.train_root)
    test_root = Path(args.test_root)

    source = local_source_root.resolve()
    targets = [test_root.resolve()] + ([] if args.test_only else [train_root.resolve()])
    for i, target in enumerate(targets):
        if target == source or target in source.parents or source in target.parents:
            raise ValueError('source and output roots must not overlap')
        if any(target == other or target in other.parents or other in target.parents for other in targets[:i]):
            raise ValueError('train and test roots must not overlap')
        if target.exists() and not args.clean_target:
            raise FileExistsError('output exists; choose a new root or explicitly use --clean-target: ' + str(target))
    if args.sync_source:
        if not args.remote_host or not args.remote_root:
            raise ValueError('--sync-source requires --remote-host and --remote-root')
        _ensure_dir(local_source_root)
        rsync_cmd = [
            'rsync', '-az', '--exclude', '_nnpgen_tools',
            '{0}:{1}/'.format(args.remote_host, args.remote_root),
            str(local_source_root) + '/'
        ]
        _run(rsync_cmd)

    requests = []
    if args.group_list:
        for source_group, output_group in _read_group_list(args.group_list, local_source_root):
            set_dirs = _list_set_dirs(source_group)
            if not set_dirs:
                raise RuntimeError('No set.* directories found in selected group: {0}'.format(source_group))
            dataset_name = output_group.parts[0] if output_group.parts else source_group.name
            for src_set in set_dirs:
                requests.append({
                    'dataset': dataset_name,
                    'relative_group': str(output_group.relative_to(Path(dataset_name))) if len(output_group.parts) > 1 else '.',
                    'output_group': output_group,
                    'source_group': src_set.parent,
                    'source_set': src_set,
                })
    else:
        datasets = _list_dataset_dirs(local_source_root)
        if not datasets:
            raise RuntimeError('No dataset directories found in local source root: {0}'.format(local_source_root))
        for ds in datasets:
            for src_set in _list_set_dirs(ds):
                src_group_root = src_set.parent
                rel_group = src_group_root.relative_to(ds)
                requests.append({
                    'dataset': ds.name,
                    'relative_group': str(rel_group),
                    'output_group': Path(ds.name) / rel_group,
                    'source_group': src_group_root,
                    'source_set': src_set,
                })

    if not requests:
        raise RuntimeError('No selected dataset groups found')

    destinations = set()
    for request in requests:
        key = (str(request['output_group']), request['source_set'].name)
        if key in destinations:
            raise ValueError('duplicate output set: ' + str(key))
        destinations.add(key)
        folder = request['source_set']
        actual_source = request['source_group'].resolve()
        for target in targets:
            if target == actual_source or target in actual_source.parents or actual_source in target.parents:
                raise ValueError('selected source and output roots must not overlap')
        arrays = [np.load(folder / (name + '.npy'), mmap_mode='r') for name in ('energy', 'box', 'coord', 'force')]
        virial = folder / 'virial.npy'
        if virial.exists():
            arrays.append(np.load(virial, mmap_mode='r'))
        n = len(arrays[0])
        if n < 2 or any(len(a) != n or not np.isfinite(a).all() for a in arrays):
            raise ValueError('source arrays must contain at least two finite aligned frames: ' + str(folder))

    if args.clean_target:
        if not args.test_only and train_root.exists():
            shutil.rmtree(str(train_root))
        if test_root.exists():
            shutil.rmtree(str(test_root))
    if not args.test_only:
        _ensure_dir(train_root)
    _ensure_dir(test_root)

    split_rows = []
    dataset_stats = {}

    for request in requests:
        output_group = Path(request['output_group'])
        train_group_root = train_root / output_group
        test_group_root = test_root / output_group
        row = _save_group_split(
            src_group_root=request['source_group'],
            src_set_dir=request['source_set'],
            train_group_root=train_group_root,
            test_group_root=test_group_root,
            test_ratio=args.test_ratio,
            base_seed=args.seed,
            write_train=not args.test_only,
            seed_key=str(output_group / request["source_set"].name),
        )
        row['dataset'] = request['dataset']
        row['relative_group'] = request['relative_group']
        split_rows.append(row)
        stats = dataset_stats.setdefault(request['dataset'], {'dataset': request['dataset'], 'groups': 0, 'frames_total': 0, 'frames_train': 0, 'frames_test': 0})
        stats['groups'] += 1
        stats['frames_total'] += row['frames_total']
        stats['frames_train'] += row['frames_train']
        stats['frames_test'] += row['frames_test']

    for root in ([test_root] if args.test_only else [train_root, test_root]):
        for group in sorted(set(root / Path(row['output_group']) for row in requests)):
            sets = sorted(group.glob('set.*'))
            for name in ('energy', 'box', 'coord', 'force', 'virial'):
                paths = [d / (name + '.npy') for d in sets]
                present = [p for p in paths if p.exists()]
                if not present:
                    continue
                if len(present) != len(paths):
                    raise ValueError('inconsistent field across sets: ' + name)
                values = np.concatenate([np.load(p) for p in paths], axis=0)
                _write_raw(group / (name + '.raw'), values.reshape(len(values), -1))

    dataset_rows = list(dataset_stats.values())

    summary = {
        'created_at': _now(),
        'remote_host': args.remote_host,
        'remote_root': args.remote_root,
        'local_source_root': str(local_source_root),
        'train_root': str(train_root),
        'test_root': str(test_root),
        'test_ratio': float(args.test_ratio),
        'seed': int(args.seed),
        'group_list': str(args.group_list) if args.group_list else '',
        'test_only': bool(args.test_only),
        'datasets': dataset_rows,
        'totals': {
            'datasets': len(dataset_rows),
            'groups': int(sum(d['groups'] for d in dataset_rows)),
            'frames_total': int(sum(d['frames_total'] for d in dataset_rows)),
            'frames_train': int(sum(d['frames_train'] for d in dataset_rows)),
            'frames_test': int(sum(d['frames_test'] for d in dataset_rows)),
        },
        'groups': split_rows,
    }

    sp = Path(args.summary_path)
    _ensure_dir(sp.parent)
    sp.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')

    print(json.dumps(summary['totals'], indent=2, sort_keys=True))
    for d in dataset_rows:
        print('{dataset}: groups={groups} total={frames_total} train={frames_train} test={frames_test}'.format(**d))
    print('[Saved] {0}'.format(sp))


if __name__ == '__main__':
    main()
