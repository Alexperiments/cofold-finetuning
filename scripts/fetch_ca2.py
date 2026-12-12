#!/usr/bin/env python3
"""Download the frozen CA2 co-crystals and ligand dictionaries from RCSB PDB."""

import argparse
from pathlib import Path
from urllib.request import urlopen

from ca2_manifest import benchmark_cases, load_manifest, reference_path
from script_io import atomic_output_path, verify_sha256


def fetch(url: str, destination: Path, expected_sha256: str | None = None) -> None:
    if destination.exists():
        if expected_sha256 is not None:
            verify_sha256(destination, expected_sha256)
        return

    with atomic_output_path(destination) as staging:
        staging.touch(mode=0o600)
        with urlopen(url, timeout=60) as response:
            staging.write_bytes(response.read())
        if expected_sha256 is not None:
            verify_sha256(staging, expected_sha256, source=url)


def main(manifest: Path, output: Path) -> None:
    cases = benchmark_cases(load_manifest(manifest))
    references = output / "references"
    dictionaries = output / "ccd"
    references.mkdir(parents=True, exist_ok=True)
    dictionaries.mkdir(parents=True, exist_ok=True)
    for case in cases:
        reference = reference_path(case, references)
        fetch(
            f"https://files.rcsb.org/download/{reference.name}",
            reference,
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
