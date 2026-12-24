"""``sources.yaml``: where a machine folder's engineering data are recorded, outside it (ADR 0024).

::

    sources:
      lines:                                    # a name of ours, used as lines or lines#record
        title: LTR-RTE Transfer Line Parameter Database
        file: ../parameter_databases/04_LTR-RTE Transfer Line Parameter Database.xlsx
        owner: ...
        read: 2026-12-22                        # when our numbers were last taken from it
        sha256: ...                             # the file's then
    links:
      ltr/ltr_dip02: [lines#magnets_feb2026/LTR_DIP04]

The numbers the beam or a check needs are in the device files, each with ``from`` (``limits_from``): a
source and the record in it. Everything else about a component stays where its engineers keep it, one
link away: ``links``, by ``branch/occurrence``, or a pattern of them (``ltr/ltr_qua*``).
"""

import datetime
import fnmatch
import hashlib
import os
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from pydantic import TypeAdapter, ValidationError

from eicvibe.domain.lattice import Lattice
from eicvibe.domain.machine import ExternalSource, MachineDescription, SourceRef, split_ref
from eicvibe.domain.machine.power import CalibrationSource, TransferFunction

from .device_files import SOURCES_FILE, References
from .yamlio import FileError, mapping, read_yaml, write_yaml

if TYPE_CHECKING:
    from .machine import Machine

_REFS = TypeAdapter(tuple[SourceRef, ...])

_HEADER = """Where this machine's engineering data are recorded (ADR 0024). Engineers keep them in their own
systems; this folder keeps the numbers the beam or a check needs, and links to the rest.
sources: each named once: title, where it is (file, relative to this folder; url, in which {record} takes
  a record's name; document, its number; or tool, an engineering tool this computer knows, with its
  inputs), owner, revision, and read and sha256: when our numbers were last taken from it, and its file's
  digest then. The device files refer to one as name#record, e.g. lines#magnets_feb2026/LTR_DIP04.
links: records of a component, by branch/occurrence or a pattern (ltr/ltr_qua*): a list of name#record.
`eicvibe sources` shows what rests on each source and what has none; `eicvibe check` says which changed."""


@dataclass(frozen=True)
class Sources:
    """A machine's external sources, and its components' records in them."""

    sources: Mapping[str, ExternalSource] = field(default_factory=dict)
    links: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """References by occurrence id."""
    unplaced: tuple[str, ...] = ()
    """Links of no occurrence of the lattice, as the file writes them."""


class Use(NamedTuple):
    """Something in the machine's files that refers to a source."""

    what: str
    """``transfer functions``, ``limits`` or ``components``."""
    where: str
    ref: str


def read_sources(folder: Path, lattice: Lattice) -> Sources:
    """The folder's ``sources.yaml``; no sources without the file."""
    path = Path(folder) / SOURCES_FILE
    if not path.is_file():
        return Sources()
    data = _mapping(read_yaml(path) or {}, path, "the file")
    if unknown := sorted(set(data) - {"sources", "links"}):
        raise FileError(path, f"has sources and links, not {', '.join(unknown)}")
    sources = {}
    for name, entry in _mapping(data.get("sources") or {}, path, "sources").items():
        try:
            _REFS.validate_python((name,))
            if "#" in str(name):
                raise FileError(path, f"source {name}: a name has no #")
            sources[str(name)] = ExternalSource.model_validate(dict(_mapping(entry, path, f"source {name}")))
        except ValidationError as error:
            raise FileError(path, f"source {name}: {error}") from None
    occurrences = References(lattice).id
    links: dict[str, tuple[str, ...]] = {}
    unplaced = []
    for pattern, refs in _mapping(data.get("links") or {}, path, "links").items():
        try:
            records = _REFS.validate_python(refs)
        except ValidationError as error:
            raise FileError(path, f"links of {pattern}: {error}") from None
        placed = [i for ref, i in occurrences.items() if fnmatch.fnmatchcase(ref, str(pattern))]
        if not placed:
            unplaced.append(str(pattern))
        for occurrence in placed:
            links[occurrence] = tuple(dict.fromkeys((*links.get(occurrence, ()), *records)))
    return Sources(sources, links, tuple(unplaced))


def take_from(folder: Path, files: Mapping[str, Path], home: Path | None = None) -> Path | None:
    """Record in ``sources.yaml`` that numbers were just taken from ``files``, by their sources' names.

    A source not there yet is added, titled after its file; of one that is, only its file, digest and
    date change, and only where the file did. ``home``: the machine folder the paths are relative to,
    where ``folder`` is a draft of it. Returns the file, or None where nothing changed.
    """
    path = Path(folder) / SOURCES_FILE
    home = Path(home or folder).resolve()
    data = read_yaml(path) if path.is_file() else None
    fresh = data is None
    if fresh:
        data = mapping([("sources", mapping())])
    if data.get("sources") is None:
        data["sources"] = mapping()
    changed = False
    for name, file in files.items():
        now = {
            "file": Path(os.path.relpath(Path(file).resolve(), home)).as_posix(),
            "read": datetime.date.today(),
            "sha256": _digest(Path(file)),
        }
        entry = data["sources"].setdefault(name, mapping([("title", Path(file).stem)]))
        if entry.get("file") == now["file"] and entry.get("sha256") == now["sha256"]:
            continue
        for key, value in now.items():
            entry[key] = value
        changed = True
    return write_yaml(path, data, _HEADER if fresh else None) if changed else None


def uses(machine: Machine) -> list[Use]:
    """Every reference to a source in the machine's files."""
    found: dict[Use, None] = {}
    refs = References(machine.lattice).ref
    for supply in machine.description.supplies:
        for circuit in supply.circuits:
            where = supply.key if circuit.plane is None else f"{supply.key} {circuit.plane}"
            for transfer in _transfers(circuit.magnets):
                if transfer.origin:
                    found[Use("transfer functions", _summary(transfer), transfer.origin)] = None
            if circuit.limits_from:
                found[Use("limits", where, circuit.limits_from)] = None
    for station in machine.description.rf:
        if station.limits_from:
            found[Use("limits", refs[station.occurrence], station.limits_from)] = None
    for occurrence, records in machine.sources.links.items():
        for ref in records:
            found[Use("components", refs[occurrence], ref)] = None
    return list(found)


def source_problems(folder: Path, machine: Machine) -> list[str]:
    """References to sources the folder does not name, links of no component, and files that changed
    since the folder's numbers were taken from them. A file that is not on this computer is no problem."""
    known = machine.sources.sources
    problems = []
    unknown: dict[str, list[Use]] = {}
    for use in uses(machine):
        name, _ = split_ref(use.ref)
        if name not in known:
            unknown.setdefault(name, []).append(use)
    for name, found in unknown.items():
        more = f" and {len(found) - 1} more" if len(found) > 1 else ""
        problems.append(f"{SOURCES_FILE} has no source {name!r} ({found[0].what} of {found[0].where}{more})")
    problems += [f"links of {pattern}: no such occurrence" for pattern in machine.sources.unplaced]
    for name, source in known.items():
        if _state(folder, source) == "changed":
            read = f" on {source.read}" if source.read else ""
            problems.append(
                f"{name}: {source.file} changed since its numbers were taken{read} (`eicvibe sources` "
                "says which)"
            )
    return problems


def sources_report(folder: Path, machine: Machine) -> list[str]:
    """What rests on each source, and by branch how much of the machine's supplies has one."""
    known = machine.sources.sources
    by_source: dict[str, Counter] = {name: Counter() for name in known}
    for use in uses(machine):
        name, _ = split_ref(use.ref)
        by_source.setdefault(name, Counter())[use.what] += 1
    lines = [f"{len(known)} sources"]
    for name, counts in by_source.items():
        source = known.get(name)
        if source is None:
            lines.append(f"  {name}: not in {SOURCES_FILE}")
        else:
            lines.append(f"  {name}: {source.title}")
            lines.append(f"    {_whereabouts(folder, source)}; owner {source.owner or 'not given'}")
        used = ", ".join(f"{n} {what if n > 1 else what.removesuffix('s')}" for what, n in counts.items())
        lines.append(f"    {used or 'nothing refers to it'}")
    lines += ["", "supplies' circuits, by branch:"]
    titles = ("measured", "design", "placeholder", "limits recorded", "limits assumed")
    rows = _by_branch(machine.lattice, machine.description)
    width = max([len(b) for b in rows] + [6])
    lines.append(f"  {'branch':<{width}}  " + "  ".join(titles))
    for branch, counts in rows.items():
        numbers = "  ".join(f"{counts[title]:>{len(title)}}" for title in titles)
        lines.append(f"  {branch:<{width}}  {numbers}")
    stations = machine.description.rf
    recorded = sum(bool(s.limits_from) for s in stations)
    lines.append(f"RF stations' ranges: {recorded} recorded, {len(stations) - recorded} assumed")
    unsaid = {
        _summary(t)
        for s in machine.description.supplies
        for c in s.circuits
        for t in _transfers(c.magnets)
        if t.source is not CalibrationSource.PLACEHOLDER and not t.origin
    }
    if unsaid:
        lines.append(f"{len(unsaid)} transfer functions of designs or measurements do not say from where")
    return lines


def _by_branch(lattice: Lattice, description: MachineDescription) -> dict[str, Counter]:
    rows: dict[str, Counter] = {b.name: Counter() for b in lattice.branches}
    order = [CalibrationSource.PLACEHOLDER, CalibrationSource.DESIGN, CalibrationSource.MEASURED]
    for supply in description.supplies:
        for circuit in supply.circuits:
            placed = lattice.placement(circuit.magnets[0].occurrences[0])
            row = rows[lattice.branch(placed.branch_id).name]
            row[min((t.source for t in _transfers(circuit.magnets)), key=order.index).value] += 1
            row["limits recorded" if circuit.limits_from else "limits assumed"] += 1
    return {branch: row for branch, row in rows.items() if row}


def _transfers(magnets: Iterable[Any]) -> list[TransferFunction]:
    return [magnet.transfer for magnet in magnets]


def _summary(transfer: TransferFunction) -> str:
    """A transfer function in few words, enough to tell those of one source apart."""
    if transfer.kind == "polynomial":
        return f"{transfer.coefficients[1]:.6g} {transfer.field_unit}/{transfer.engineering_unit}"
    if transfer.kind == "table":
        return f"a curve of {len(transfer.currents)} points in {transfer.field_unit}"
    return f"{transfer.service} {transfer.magnet}"


def _state(folder: Path, source: ExternalSource) -> str:
    """``same``, ``changed``, ``missing`` (not on this computer) or ``unknown`` (no file, or no digest)."""
    if source.file is None:
        return "unknown"
    file = Path(folder) / source.file
    if not file.is_file():
        return "missing"
    if source.sha256 is None:
        return "unknown"
    return "same" if _digest(file) == source.sha256 else "changed"


def _whereabouts(folder: Path, source: ExternalSource) -> str:
    places = []
    if source.file:
        said = {"changed": " (changed since)", "missing": " (not on this computer)"}
        places.append(source.file + said.get(_state(folder, source), ""))
    places += [source.url] if source.url else []
    places += [f"document {source.document}"] if source.document else []
    places += [f"tool {source.tool}"] if source.tool else []
    if source.revision:
        places.append(f"revision {source.revision}")
    if source.read:
        places.append(f"read {source.read}")
    return ", ".join(places)


def _digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _mapping(value: Any, path: Path, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise FileError(path, f"{where} must be a mapping")
    return value
