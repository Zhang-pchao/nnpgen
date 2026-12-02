"""Convert canonical force-only NPZ records to a validated LMDB dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .lmdb import write_force_lmdb


def convert(manifest, output):
    """Read explicit NPZ files with coords, cells, atom_types, forces, atom_pref.

    Frame coordinates and forces are in angstrom and eV/angstrom. Atom weights
    are positive linear weights. No energy or virial placeholders are created.
    Project-specific centroid sampling and teacher qualification stay upstream.
    """
    manifest = Path(manifest).resolve()
    spec = json.loads(manifest.read_text())
    records = spec["records"]
    if not records:
        raise ValueError("records must not be empty")
    paths = []
    for row in records:
        p = Path(row["path"])
        p = (manifest.parent / p).resolve() if not p.is_absolute() else p.resolve()
        if p in paths:
            raise ValueError("duplicate force record")
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest != row["sha256"]:
            raise ValueError(f"record checksum mismatch: {p}")
        paths.append(p)
    def frames():
        for path, row in zip(paths, records):
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != row["sha256"]:
                raise ValueError(f"record changed while reading: {path}")
            import io
            with np.load(io.BytesIO(payload), allow_pickle=False) as record:
                yield {k: record[k] for k in record.files}
    report = write_force_lmdb(frames(), Path(output), spec["type_map"], len(paths), int(spec["natoms"]))
    (Path(output) / "nnpgen-provenance.json").write_text(json.dumps({"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "contract": spec}, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(convert(args.manifest, args.output), indent=2))


if __name__ == "__main__":
    main()
