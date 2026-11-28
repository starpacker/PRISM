"""Code provenance for experiment records (design v2.0 §5, AGENTS.md).

A result is only auditable if it names the code that produced it.  ``HEAD``
alone is not enough: v2 was developed with uncommitted files, so the tree that
actually ran differs from any commit.  ``code_version`` therefore records the
commit, whether the tree was dirty, and a hash over the sources themselves.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]

#: Everything that can change a numerical result.
SOURCE_GLOBS = ("prism/v2/*.py", "scripts/v2_*.py")


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), *args],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:                                          # pragma: no cover
        return None


def source_hash() -> str:
    """sha256 over the tracked v2 sources, path and content, in stable order."""
    digest = sha256()
    for pattern in SOURCE_GLOBS:
        for path in sorted(ROOT.glob(pattern)):
            digest.update(path.relative_to(ROOT).as_posix().encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def code_version() -> dict:
    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD") or "uncommitted",
        "dirty": bool(status),
        "dirty_paths": sorted(line[3:] for line in (status or "").splitlines()),
        "source_hash": source_hash(),
    }
