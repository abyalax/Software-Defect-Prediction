"""Delete checkpoints that are no longer needed and fingerprint the ones that are about to be deleted."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

HASH_CHUNK_BYTES = 1 << 20


@dataclass
class PruneReport:
    """Files removed by one prune call."""

    removed: list[Path] = field(default_factory=list)
    bytes_freed: int = 0

    @property
    def gigabytes_freed(self) -> float:
        """Freed space in GB (1 GB = 1024^3 bytes, like Windows Explorer)."""
        return self.bytes_freed / 1024**3


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in chunks so a 1.5 GB checkpoint never sits in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_size(path: Path) -> int:
    """Total size in bytes of all files below ``path`` (0 when it does not exist)."""
    path = Path(path)
    if not path.exists():
        return 0
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def checkpoint_files(checkpoint_dir: Path, run_name: str, kinds: Iterable[str]) -> list[Path]:
    """Paths of ``<run_name>_<kind>.pt`` plus the ``.tmp`` leftovers of an interrupted atomic save."""
    paths: list[Path] = []
    for kind in kinds:
        final = Path(checkpoint_dir) / f"{run_name}_{kind}.pt"
        paths.extend([final, final.with_suffix(final.suffix + ".tmp")])
    return paths


def prune_files(paths: Iterable[Path], log: Callable[[str], None] | None = None) -> PruneReport:
    """Delete the given files that exist; never raises for a missing file.

    Args:
        paths: Files to delete.
        log: Optional callable that receives one line summarizing what was freed.

    Returns:
        The removed files and the freed bytes.
    """
    report = PruneReport()
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        size = path.stat().st_size
        path.unlink()
        report.removed.append(path)
        report.bytes_freed += size
    if log is not None and report.removed:
        names = ", ".join(path.name for path in report.removed)
        log(f"  pruned {len(report.removed)} file(s), freed {report.gigabytes_freed:.2f} GB: {names}")
    return report
