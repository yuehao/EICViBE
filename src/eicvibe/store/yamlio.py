"""YAML and CSV files as people read and edit them.

Round-trip YAML (ruamel.yaml) keeps comments and key order, never wraps long
lines, and writes floats so that they read back to the same value. Short
mappings and lists are written on one line (flow style), long ones one item
per line, which keeps diffs of edited files small.
"""

import csv
import io
import os
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.nodes import ScalarNode
from ruamel.yaml.representer import RoundTripRepresenter
from ruamel.yaml.scalarfloat import ScalarFloat


def _exact_float(representer: RoundTripRepresenter, value: ScalarFloat) -> ScalarNode:
    """A float read from a file, written as it was where that reads back to the same value.

    ruamel rebuilds a float it read from its digits and exponent, and some (6.341121763384612e-05)
    come out a unit in the last place off; those are written in Python's shortest exact form.
    """
    node = representer.represent_scalar_float(value)
    try:
        if float(node.value) == float(value):
            return node
    except ValueError:  # .inf, .nan: as ruamel writes them
        return node
    return representer.represent_scalar("tag:yaml.org,2002:float", repr(float(value)))


def _yaml() -> YAML:
    yaml = YAML()
    yaml.width = 1 << 16  # one item per line, however long
    yaml.indent(mapping=2, sequence=4, offset=2)
    yaml.default_flow_style = False
    yaml.representer.add_representer(ScalarFloat, _exact_float)
    return yaml


class FileError(ValueError):
    """A problem in a machine file, with where it is."""

    def __init__(self, path: Path | str, message: str) -> None:
        super().__init__(f"{path}: {message}")
        self.path = Path(path)


def written_beside(path: Path, content: bytes) -> Path:
    """``content`` in a new file beside ``path``, on the disk and with ``path``'s permissions, ready to
    be renamed onto it."""
    new = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        with new.open("wb") as out:
            out.write(content)
            out.flush()
            os.fsync(out.fileno())
        if path.exists():
            shutil.copymode(path, new)
    except BaseException:
        new.unlink(missing_ok=True)
        raise
    return new


def write_file(path: Path, text: str) -> Path:
    """Write a file whole: whoever reads it, or a write that fails, finds the old one or the new one,
    never a part."""
    target = Path(path).resolve()  # through a link, to the file it is
    target.parent.mkdir(parents=True, exist_ok=True)
    new = written_beside(target, text.encode("utf-8"))
    try:
        os.replace(new, target)
    finally:
        new.unlink(missing_ok=True)
    return path


def read_yaml(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as stream:
            return _yaml().load(stream)
    except OSError as error:
        raise FileError(path, error.strerror or str(error)) from None
    except Exception as error:  # ruamel's parser errors carry the line and column
        raise FileError(path, f"not valid YAML: {error}") from None


def write_yaml(path: Path, data: Any, header: str | None = None) -> Path:
    """Write ``data`` with ``header`` as a comment block at the top."""
    if header:
        if not isinstance(data, CommentedMap):
            data = CommentedMap(data)
        data.yaml_set_start_comment(header)
    buffer = io.StringIO()
    _yaml().dump(data, buffer)
    return write_file(path, buffer.getvalue())


def flow(value: Any) -> Any:
    """``value`` (a mapping or list, recursively) written on one line."""
    if isinstance(value, Mapping):
        out = CommentedMap((k, flow(v)) for k, v in value.items())
        out.fa.set_flow_style()
        return out
    if isinstance(value, list | tuple):
        out = CommentedSeq(flow(v) for v in value)
        out.fa.set_flow_style()
        return out
    return value


def block(items: Iterable[Any]) -> CommentedSeq:
    """A list written one item per line."""
    out = CommentedSeq(items)
    out.fa.set_block_style()
    return out


def mapping(items: Iterable[tuple[str, Any]] | Mapping[str, Any] = ()) -> CommentedMap:
    """A mapping written one key per line."""
    out = CommentedMap(items)
    out.fa.set_block_style()
    return out


def comment(container: CommentedMap, key: str, text: str) -> None:
    """A comment at the end of ``key``'s line, one space after it whatever its neighbours' are at."""
    container.yaml_add_eol_comment(text, key, column=0)


def read_table(path: Path) -> tuple[list[str], list[tuple[float, ...]]]:
    """A CSV table of numbers: its header and its rows. Lines starting with # are comments."""
    try:
        lines = [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        ]
    except OSError as error:
        raise FileError(path, error.strerror or str(error)) from None
    rows = [row for row in csv.reader(lines) if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise FileError(path, "a table needs a header line and at least one row")
    header, values = [cell.strip() for cell in rows[0]], []
    for number, row in enumerate(rows[1:], start=2):
        try:
            values.append(tuple(float(cell) for cell in row))
        except ValueError:
            raise FileError(path, f"row {number} is not all numbers: {row}") from None
        if len(values[-1]) != len(header):
            raise FileError(path, f"row {number} has {len(values[-1])} values for {len(header)} columns")
    return header, values


def write_table(
    path: Path, header: list[str], rows: Iterable[Iterable[float]], note: str | None = None
) -> Path:
    buffer = io.StringIO()
    if note:
        buffer.writelines(f"# {line}\n" for line in note.splitlines())
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows([repr(float(v)) for v in row] for row in rows)
    return write_file(path, buffer.getvalue())
