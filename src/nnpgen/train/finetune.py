#!/usr/bin/env python3
import argparse
import datetime
import json
import os
import tempfile
from pathlib import Path


def _collect_group_dirs(root: Path, require_set: bool):
    """Discover any DeepMD system root, including a directly supplied system."""
    groups = {path.parent.resolve() for path in root.rglob("set.*") if path.is_dir()}
    if not require_set:
        groups.update(path.parent.resolve() for path in root.rglob("type.raw") if path.is_file())
        groups.update(path.resolve() for path in root.rglob("group_*") if path.is_dir())
        if root.name.startswith("group_"):
            groups.add(root.resolve())
    return sorted(map(str, groups))


def _write_json(path: Path, text: str, *, replace: bool) -> None:
    """Publish a complete JSON file, refusing to clobber a new output."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.close()
            if replace:
                temporary.chmod(path.stat().st_mode)
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description='Fill finetune JSON systems arrays from split train/test roots')
    ap.add_argument('--input-json', required=True, help='Input training JSON, updated in place unless --output-json is set')
    ap.add_argument('--output-json', help='Write to a new path instead of modifying the input')
    ap.add_argument('--dry-run', action='store_true', help='Preview system selection without writing files')
    ap.add_argument('--train-root', required=True)
    ap.add_argument('--test-root', required=True)
    ap.add_argument('--backup', action='store_true', default=True)
    ap.add_argument('--no-backup', dest='backup', action='store_false')
    ap.add_argument('--require-set', action='store_true', default=True)
    ap.add_argument('--no-require-set', dest='require_set', action='store_false')
    args = ap.parse_args()

    input_json = Path(args.input_json).expanduser().resolve()
    train_root = Path(args.train_root).expanduser()
    test_root = Path(args.test_root).expanduser()

    if not input_json.is_file():
        raise FileNotFoundError('input-json not found: {0}'.format(input_json))
    if not train_root.is_dir():
        raise FileNotFoundError('train-root not found: {0}'.format(train_root))
    if not test_root.is_dir():
        raise FileNotFoundError('test-root not found: {0}'.format(test_root))

    train_systems = _collect_group_dirs(train_root, args.require_set)
    test_systems = _collect_group_dirs(test_root, args.require_set)

    if not train_systems:
        raise RuntimeError('No train systems found under: {0}'.format(train_root))
    if not test_systems:
        raise RuntimeError('No test systems found under: {0}'.format(test_root))

    overlap = sorted(set(train_systems) & set(test_systems))
    if overlap:
        raise ValueError(f'Training and validation share a system: {overlap[0]}')
    original = input_json.read_text()
    obj = json.loads(original)

    training = obj.setdefault('training', {})
    tr_data = training.setdefault('training_data', {})
    va_data = training.setdefault('validation_data', {})

    tr_data['systems'] = train_systems
    va_data['systems'] = test_systems

    output = Path(args.output_json).expanduser() if args.output_json else input_json
    if args.output_json and (output.exists() or output.is_symlink()):
        raise FileExistsError(f'Output JSON already exists: {output}')
    if not args.dry_run:
        if args.backup and not args.output_json:
            stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            backup = input_json.with_name(input_json.name + '.bak_' + stamp)
            _write_json(backup, original, replace=False)
            print('backup_json', str(backup))
        output.parent.mkdir(parents=True, exist_ok=True)
        _write_json(output, json.dumps(obj, indent=2) + '\n', replace=not args.output_json)

    print('planned_json' if args.dry_run else 'updated_json', str(output))
    print('train_systems', len(train_systems))
    print('test_systems', len(test_systems))
    print('train_first', train_systems[0])
    print('test_first', test_systems[0])


if __name__ == '__main__':
    main()
