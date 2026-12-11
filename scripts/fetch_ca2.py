#!/usr/bin/env python3
"""Download the frozen CA2 co-crystals and ligand dictionaries from RCSB PDB."""

import argparse
import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

from ca2_manifest import load_manifest


def fetch(url: str, destination: Path, expected_sha256: str | None = None) -> None:
    if destination.exists():
        if expected_sha256 is not None:
            actual = hashlib.sha256(destination.read_bytes()).hexdigest()
            if actual != expected_sha256:
                raise ValueError(f"{destination} differs from the frozen reference")
        return

    with urlopen(url, timeout=60) as response:
        payload = response.read()
    if (
        expected_sha256 is not None
        and hashlib.sha256(payload).hexdigest() != expected_sha256
    ):
        raise ValueError(f"{url} differs from the frozen reference")
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        tmp.write(payload)
        staging = Path(tmp.name)
    staging.replace(destination)


def main(manifest: Path, output: Path) -> None:
    cases = load_manifest(manifest)["cases"]
    references = output / "references"
    dictionaries = output / "ccd"
    references.mkdir(parents=True, exist_ok=True)
    dictionaries.mkdir(parents=True, exist_ok=True)
    for case in cases:
        if case["split"] == "validation_relative":
            continue
        filename = f"{case['pdb_id']}.cif.gz"
        fetch(
            f"https://files.rcsb.org/download/{filename}",
            references / filename,
            case["reference_sha256"],
        )
        if case["split"] in {"validation", "test"}:
            filename = f"{case['ligand_ccd']}.cif"
            fetch(
                f"https://files.rcsb.org/ligands/download/{filename}",
                dictionaries / filename,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.manifest, args.output)
