"""Private paths: run records, the factor pool, reports and their staging copies hold BRAIN-derived data, which never
goes into a git checkout (this repo is public). ``refuse_inside_git`` checks a set of places before anything is written
to them, following links, so a caller lists every place it will write (a file, its SQLite side files, a staging
folder) and checks them all first."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path


def inside_git_checkout(path: Path | str) -> Path | None:
    """The git checkout ``path`` lies in, links followed (``path`` need not exist yet), or None."""
    p = Path(path).resolve()
    for parent in (p, *p.parents):
        if (parent / ".git").exists():
            return parent
    return None


def refuse_inside_git(paths: Iterable[Path | str], what: str, hint: str = "") -> None:
    """``ValueError`` when any of ``paths``, resolved with its links followed (a path need not exist yet), lies inside
    a git checkout: ``what`` is private. Writes nothing."""
    for p in map(Path, paths):
        repo = inside_git_checkout(p)
        if repo is not None:
            via = "" if p.resolve() == p.absolute() else f" (it leads to {p.resolve()})"
            raise ValueError(f"{what} is private; {p} is inside the git checkout {repo}{via}{hint}")
