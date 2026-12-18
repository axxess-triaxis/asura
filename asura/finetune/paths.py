"""Checks on names and paths that come from a config file or the command line.

A config can be copied from anywhere, so a path in it must not reach outside the folders this
pipeline works in: the repository, the system's temporary folder, and any folder listed in
``ASURA_PATH_ROOTS`` (separated like ``PATH``).
"""
import os
import re
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def allowed_roots() -> list[str]:
    extra = [r for r in os.environ.get("ASURA_PATH_ROOTS", "").split(os.pathsep) if r]
    return [os.path.realpath(r) for r in (REPO, tempfile.gettempdir(), *extra)]


def inside(path) -> Path:
    """``path`` with links and ``..`` resolved. Refuses one outside the allowed folders."""
    full = os.path.realpath(path)
    for root in allowed_roots():
        if full.startswith(os.path.join(root, "")):
            return Path(full)
    raise ValueError(f"{full} is outside the allowed folders {allowed_roots()}. "
                     "Add its folder to the ASURA_PATH_ROOTS environment variable if you trust it.")


def run_name(name: str) -> str:
    """A run name that is one plain folder name."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(f"config name {name!r} must use only letters, digits, '.', '_' and '-'")
    return name


def hub_file(spec: dict) -> tuple[str, str, str]:
    """(repo, file, revision) of a Hub dataset file, pinned to a full commit hash."""
    repo, file, revision = spec["repo"], spec["file"], spec["revision"]
    part = r"[A-Za-z0-9_][A-Za-z0-9._-]*"   # cannot start with a dot, so no ".."
    if not re.fullmatch(f"{part}/{part}", repo) or not re.fullmatch(f"{part}(/{part})*", file):
        raise ValueError(f"not a Hub dataset file: {repo!r} {file!r}")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"revision {revision!r} of {repo} must be a full 40-character commit hash")
    return repo, file, revision
