"""Package the schem-architect project into a clean distributable ZIP archive."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_ZIP = ROOT.parent / "schem-architect.zip"

EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", ".venv", "venv", "builds", ".git"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".tmp", ".bak", ".zip"}


def build_zip(output_path: Path = OUTPUT_ZIP) -> Path:
    """Create a ZIP containing all source, tests, frontend, and config files."""
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(ROOT.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(ROOT)
            if any(part in EXCLUDE_DIRS for part in rel.parts):
                continue
            if path.suffix in EXCLUDE_SUFFIXES:
                continue
            if path.name == ".env":
                continue
            zf.write(path, arcname=f"schem-architect/{rel.as_posix()}")
    return output_path


if __name__ == "__main__":
    out = build_zip()
    print(f"Created {out} ({out.stat().st_size} bytes)")
