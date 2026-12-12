"""Convert canonical force-only NPZ records to a validated LMDB dataset."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import BadZipFile


from .lmdb import write_force_lmdb


def convert(manifest, output):
    """Read explicit NPZ files with coords, cells, atom_types, forces, atom_pref.

    Frame coordinates and forces are in angstrom and eV/angstrom. Atom weights
    are positive linear weights. No energy or virial placeholders are created.
    Project-specific centroid sampling and teacher qualification stay upstream.
    """
    import numpy as np

    manifest = Path(manifest).expanduser().resolve()
    content = manifest.read_bytes()
    spec = json.loads(content)
    if not isinstance(spec, dict) or "type_map" not in spec or "natoms" not in spec:
        raise ValueError("force manifest requires type_map, natoms and records")
    records = spec.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a nonempty list")
    paths = {}
    for index, row in enumerate(records):
        if not isinstance(row, dict) or not isinstance(row.get("path"), str) or not row["path"].strip():
            raise ValueError(f"record {index} requires a path")
        path = (manifest.parent / row["path"]).resolve()
        if path in paths:
            raise ValueError(f"duplicate force record: {path}")
        digest = row.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"invalid SHA256 checksum for record {index}")
        paths[path] = digest

    def frames():
        for path, digest in paths.items():
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"record checksum mismatch: {path}")
            try:
                record = np.load(io.BytesIO(payload), allow_pickle=False)
                if isinstance(record, np.ndarray):
                    raise ValueError("expected NPZ")
                with record:
                    if len(record.files) != len(set(record.files)):
                        raise ValueError("duplicate NPZ keys")
                    frame = {k: record[k] for k in record.files}
            except (ValueError, EOFError, BadZipFile) as exc:
                raise ValueError(f"invalid NPZ force record {path}: {exc}") from exc
            yield frame

    return write_force_lmdb(
        frames(), Path(output), spec["type_map"], len(paths), spec["natoms"],
        provenance={"manifest_sha256": hashlib.sha256(content).hexdigest(), "contract": spec},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(convert(args.manifest, args.output), indent=2))


if __name__ == "__main__":
    main()
