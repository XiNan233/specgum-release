"""Generate or verify SHA-256 checksums for the SpecGUM release repository."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = REPO_ROOT / "RELEASE_MANIFEST.sha256"

TRACKED_GLOBS = [
    "README.md",
    "LICENSE",
    "pyproject.toml",
    "requirements.txt",
    ".gitignore",
    "verify_release.py",
    "specgum/*.py",
    "scripts/*.py",
    "manifests/*.json",
    "results/*.json",
    "tests/*.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files() -> list[Path]:
    found: set[Path] = set()
    for pattern in TRACKED_GLOBS:
        found.update(p for p in REPO_ROOT.glob(pattern) if p.is_file())
    return sorted(found, key=lambda p: p.relative_to(REPO_ROOT).as_posix())


def generate() -> None:
    lines = []
    for path in collect_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        lines.append(f"{sha256_file(path)}  {rel}")
    MANIFEST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[OK] Wrote {len(lines)} SHA-256 entries to {MANIFEST_PATH.name}")


def verify(run_tests: bool = True) -> None:
    if not MANIFEST_PATH.is_file():
        print(f"[FAIL] Missing {MANIFEST_PATH.name}")
        sys.exit(1)
    entries = [
        line.strip().split("  ", 1)
        for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    failures = 0
    for expected, rel in entries:
        path = REPO_ROOT / rel
        if not path.is_file():
            print(f"[MISSING] {rel}")
            failures += 1
            continue
        actual = sha256_file(path)
        if actual != expected:
            print(f"[MISMATCH] {rel}: expected {expected[:12]} got {actual[:12]}")
            failures += 1
    if failures:
        print(f"[FAIL] {failures}/{len(entries)} files failed SHA-256 verification.")
        sys.exit(1)
    print(f"[PASS] {len(entries)}/{len(entries)} release files verified against {MANIFEST_PATH.name}.")
    if run_tests:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(REPO_ROOT / "tests"), "-v"],
            cwd=str(REPO_ROOT),
        )
        if proc.returncode != 0:
            sys.exit(proc.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate or verify SpecGUM release checksums.")
    parser.add_argument("--generate", action="store_true", help="Regenerate RELEASE_MANIFEST.sha256")
    parser.add_argument("--no-tests", action="store_true", help="Skip unit tests during verification")
    args = parser.parse_args()
    if args.generate:
        generate()
    else:
        verify(run_tests=not args.no_tests)
