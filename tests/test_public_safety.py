"""Guard for a public repository: nothing rights-encumbered may become trackable.

Runs `git ls-files` over tracked + untracked-but-not-ignored files, i.e. exactly what
`git add -A` would stage, and fails on artwork, derived data, or model weights.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".avif",
    ".npz", ".npy", ".parquet", ".pkl",
    ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".bin",
    ".html",
}  # fmt: skip
FORBIDDEN_DIRS = ("data/", "runs/")
# Artwork-free charts and hand-written fixtures are the only allowed exceptions.
ALLOWED_PREFIXES = ("docs/public/", "tests/fixtures/")


def _stageable_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in out.stdout.splitlines() if line]


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="no git")
def test_nothing_rights_encumbered_is_stageable():
    bad = [
        f
        for f in _stageable_files()
        if not f.startswith(ALLOWED_PREFIXES)
        and (f.startswith(FORBIDDEN_DIRS) or Path(f).suffix.lower() in FORBIDDEN_SUFFIXES)
    ]
    assert not bad, f"would publish artwork-derived or binary files: {bad}"


def test_fixture_contains_no_real_asset_url():
    # Fixtures are hand-written; they must not point at the official image server.
    for path in (ROOT / "tests" / "fixtures").glob("*.html"):
        assert "zukan.pokemon.co.jp/zukan-api" not in path.read_text(), path
