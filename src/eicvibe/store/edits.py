"""A change of several of a machine folder's files made as one: all of it, or none (ADR 0005).

An import replaces the lattice files, machine.yaml and perhaps the device files. Where it stopped half
way, or left references to magnets that are gone, the folder no longer loaded. So a tool that changes
more than one file edits a copy, in a scratch folder; the copy must load; only then do its files replace
the folder's::

    with edited(folder) as draft:
        write_lattice(lattice, draft)
"""

import contextlib
import os
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path

from .yamlio import FileError, written_beside

#: What a machine folder is made of. Anything else in it (build/, runs, measurements, .git) is left alone.
PARTS = (
    "machine.yaml",
    "naming.yaml",
    "routes.yaml",
    "import.yaml",
    "sources.yaml",
    "lattice",
    "devices",
    "settings",
    "beams",
    "ramps",
    "pulses",
    "tasks",
)
_SUFFIXES = {".yaml", ".csv"}


@contextlib.contextmanager
def edited(folder: str | Path) -> Iterator[Path]:
    """Edit a machine folder as one change: yields a copy of its files to write to, which replace the
    folder's when the block ends.

    Nothing in the folder changes if the block raises, if the copy then does not load, or if someone
    saved one of the files to be replaced in the meantime: the FileError says which. The files are
    written beside the ones they replace first and renamed after, machine.yaml last, so a new folder is
    a machine folder only once it is whole; a rename that fails puts back those before it. Files are
    changed or added, never removed.
    """
    from .machine import load_machine

    folder = Path(folder)
    before = _files(folder)
    with tempfile.TemporaryDirectory(prefix="eicvibe-edit-") as scratch:
        draft = Path(scratch) / folder.resolve().name
        draft.mkdir()
        for name, content in before.items():
            (draft / name).parent.mkdir(parents=True, exist_ok=True)
            (draft / name).write_bytes(content)
        said = "nothing was written"
        try:
            yield draft
            said += ", as with this change the folder would not load"
            load_machine(draft)
        except FileError as error:
            problem = str(error).replace(f"{draft}{os.sep}", "")
            raise FileError(folder, f"{said}: {problem}") from error
        after = _files(draft)
        _replace(folder, before, {n: c for n, c in after.items() if before.get(n) != c})
        for path in draft.rglob("*"):  # folders kept for what is to come (measurements/)
            if path.is_dir():
                (folder / path.relative_to(draft)).mkdir(parents=True, exist_ok=True)


def _files(folder: Path) -> dict[Path, bytes]:
    """The contents of a machine folder's files, by their path in it."""
    found = {}
    for part in PARTS:
        path = folder / part
        inside = sorted(path.rglob("*")) if path.is_dir() else [path]
        for file in inside:
            if file.is_file() and file.suffix in _SUFFIXES:
                found[file.relative_to(folder)] = file.read_bytes()
    return found


def _replace(folder: Path, before: Mapping[Path, bytes], changed: Mapping[Path, bytes]) -> None:
    """Put the ``changed`` files in ``folder``, all or none, where it is still as it was ``before``."""
    order = sorted(changed, key=lambda name: (name == Path("machine.yaml"), name))
    ready: list[tuple[Path, Path]] = []  # a file, and its new content beside it
    replaced: list[Path] = []
    try:
        for name in order:  # everything that takes room or time, before anything changes
            target = (folder / name).resolve()  # through a link, to the file it is
            target.parent.mkdir(parents=True, exist_ok=True)
            ready.append((target, written_beside(target, changed[name])))
        for name in order:
            now = (folder / name).read_bytes() if (folder / name).is_file() else None
            if now != before.get(name):
                raise FileError(folder / name, "changed while it was being replaced; nothing was written")
        for (target, new), name in zip(ready, order, strict=True):
            os.replace(new, target)
            replaced.append(name)
    except BaseException:
        for name in reversed(replaced):
            target = (folder / name).resolve()
            if name in before:
                os.replace(written_beside(target, before[name]), target)
            else:
                target.unlink(missing_ok=True)
        raise
    finally:
        for _, new in ready:
            new.unlink(missing_ok=True)
