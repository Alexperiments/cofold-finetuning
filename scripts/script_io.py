"""File integrity checks and atomic writes for the benchmark scripts."""

import hashlib
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def verify_sha256(path: Path, expected: str, *, source: str | None = None) -> None:
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{source or path} differs from the frozen reference")


@contextmanager
def atomic_output_path(destination: Path) -> Iterator[Path]:
    """Publish a complete file and clean up staging files if writing fails."""
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        staging = Path(directory) / f"{destination.name}.part"
        yield staging
        staging.replace(destination)
