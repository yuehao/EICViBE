"""A machine folder: the files people edit, and what is built from them (ADR 0005).

::

    machine.yaml              index: name, root and branches in beam order, provenance
    lattice/<branch>.yaml     each branch: element definitions and its line
    lattice/shared.yaml       components several branches pass through
    naming.yaml               EIC naming rules
    devices/power.yaml        supplies, strings and transfer functions
    devices/transfer/*.csv    measured transfer functions
    devices/diagnostics.yaml  BPMs and tune monitors
    devices/rf.yaml           RF stations
    routes.yaml               the beam's paths through several branches, by branch name
    settings/*.yaml           operating settings, e.g. a mode's magnet strengths
    beams/<branch>.yaml, .csv the beam delivered at a branch's start (ADR 0012)
    ramps/<name>.yaml, .csv   a ring's ramp: its energy and RF programs (ADR 0013)
    pulses/<name>.yaml        a ring's pulsed kickers: its injection and extraction (ADR 0019)
    import.yaml               how the lattice files are made from the design files (ADR 0020)
    sources.yaml              where the engineering data are recorded, outside the folder (ADR 0024)
    tasks/<name>.yaml         commissioning tasks: one simulation each, as a script runs it (ADR 0021)
    measurements/             reserved: the magnetic measurement database
    build/                    written by ``eicvibe build``; never edited

:func:`load_machine` reads the lattice and assembles the registry from these
files, every time, so an edit counts as soon as it is saved.
"""

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any

from eicvibe.domain.lattice import DESIGN, ElementKind, Lattice, Route, design_values, route_through
from eicvibe.domain.machine import MachineDescription, MachineRegistry, assemble_registry
from eicvibe.domain.machine.pulses import RingPulses, pulse_problems
from eicvibe.domain.machine.ramps import RampProfile, ramp_problems, ramp_rf_problems

from .beams import BEAMS_DIR, DeliveredBeam, read_beams
from .device_files import References, read_devices, write_devices
from .edits import edited
from .lattice_files import (
    _BRANCH_HEADER,
    LATTICE_DIR,
    OLD_BRANCH_HEADERS,
    SHARED_FILE,
    branch_order,
    read_lattice,
    write_lattice,
)
from .pulses import PULSES_DIR, read_pulses
from .ramps import RAMPS_DIR, read_ramps
from .sources import Sources, read_sources, source_problems
from .yamlio import FileError, block, flow, mapping, read_yaml, write_yaml

MACHINE_FILE = "machine.yaml"
SETTINGS_DIR = "settings"
BUILD_DIR = "build"
FORMAT = "eicvibe-machine 1"

_MACHINE_HEADER = """The {name} machine for EICViBE (ADR 0005). People edit these files; `eicvibe check`
validates them and `eicvibe build` writes build/ (never edit build/).
  lattice/<branch>.yaml     each branch: element definitions and its line, in beam order
  lattice/shared.yaml       components several branches pass through (one magnet, several beams)
  naming.yaml               EIC naming rules
  devices/power.yaml        power supplies, strings and transfer functions (devices/transfer/*.csv)
  devices/diagnostics.yaml  BPMs and tune monitors
  devices/rf.yaml           RF stations
  settings/*.yaml           operating settings, e.g. a mode's magnet strengths
  beams/, ramps/            beams delivered at branch starts; rings' ramps (energy and RF programs)
  pulses/                   rings' pulsed kickers: their injection and extraction programs
  import.yaml               how the lattice files are made from the design files (`eicvibe import`)
  sources.yaml              where the engineering data are recorded, outside the folder (`eicvibe sources`)
  tasks/                    commissioning tasks, one simulation each (`eicvibe-virtual task`)
  measurements/             reserved: magnetic measurements"""

_SETTINGS_HEADER = """{description}
Values replace the lattice's: occurrence (branch/name) -> parameter -> value, in lattice units."""


@dataclass(frozen=True)
class Setting:
    """One value of an operating mode: a lattice parameter of an occurrence."""

    occurrence: str
    parameter: str
    value: float


@dataclass(frozen=True)
class Machine:
    folder: Path
    lattice: Lattice
    description: MachineDescription
    registry: MachineRegistry
    source: dict[str, Any]
    """Provenance of the lattice, as machine.yaml records it."""
    routes: tuple[Route, ...] = ()
    """The beam's paths through several branches (routes.yaml)."""
    beams: dict[str, DeliveredBeam] = field(default_factory=dict)
    """Beams delivered at branch starts (beams/), by branch name (ADR 0012)."""
    ramps: dict[str, RampProfile] = field(default_factory=dict)
    """Rings' ramps (ramps/), by name (ADR 0013)."""
    pulses: dict[str, RingPulses] = field(default_factory=dict)
    """Rings' pulsed kickers (pulses/), by name (ADR 0019)."""
    sources: Sources = field(default_factory=Sources)
    """Where its engineering data are recorded, outside the folder (sources.yaml, ADR 0024)."""


ROUTES_FILE = "routes.yaml"
ROUTES_HEADER = """\
Routes: the beam's paths through several branches, by branch name in beam order.
A route enters a branch where the previous branch's fork lands and leaves it at its fork
to the next branch, going round a ring when that fork lies behind; a route that ends in a
ring it entered part-way goes round once. A route whose beam is stored in a ring before it
leaves it (an accumulator) says so: {branches: [...], stored: [ring]}; it leaves on the
ring's own periodic optics. turns: {ring: n} goes round a ring n full turns before going on to
its fork (a synchrotron's beam, shown once round before it is extracted); accelerated: [ring]
leaves a ring at the next branch's momentum (the ring ramps the beam, its optics unchanged).
mode: a route run with an operating mode's settings (settings/<mode>.yaml) in place of the lattice's.
"""


def read_routes(folder: Path, lattice: Lattice) -> tuple[Route, ...]:
    """The routes in a machine folder's ``routes.yaml``; none without the file."""
    return read_routes_file(Path(folder) / ROUTES_FILE, lattice)


def read_routes_file(path: Path, lattice: Lattice) -> tuple[Route, ...]:
    """The routes in a routes file; none without the file.

    A route is ``name: [branch, ...]``, or ``name: {branches: [...], stored: [ring, ...],
    turns: {ring: n}, accelerated: [ring, ...], mode: <mode>}`` for one whose beam is stored in rings
    it leaves (an accumulator), goes round a ring n turns before going on, is accelerated in a ring, or
    is run with an operating mode's settings.
    """
    path = Path(path)
    if not path.is_file():
        return ()
    data = read_yaml(path) or {}
    entries = data.get("routes") if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        raise FileError(path, "needs a mapping 'routes' of route names to lists of branch names")
    routes = []
    for name, entry in entries.items():
        stored, turns, accelerated, mode = [], {}, [], None
        if isinstance(entry, dict):
            branches, stored = entry.get("branches"), entry.get("stored") or []
            turns, accelerated = entry.get("turns") or {}, entry.get("accelerated") or []
            mode = str(entry["mode"]) if entry.get("mode") else None
            if not isinstance(stored, list) or not isinstance(accelerated, list):
                raise FileError(
                    path, f"route {name}: give the rings it stores or accelerates the beam in as lists"
                )
            if not isinstance(turns, dict) or not all(isinstance(n, int) for n in turns.values()):
                raise FileError(path, f"route {name}: give its turns as {{ring: whole number}}")
        else:
            branches = entry
        if not isinstance(branches, list) or not branches:
            raise FileError(path, f"route {name}: give its branches as a list of names")
        try:
            routes.append(
                route_through(
                    lattice,
                    str(name),
                    [str(b) for b in branches],
                    [str(r) for r in stored],
                    {str(r): int(n) for r, n in turns.items()},
                    [str(r) for r in accelerated],
                    None if mode == DESIGN else mode,
                )  # fmt: skip
            )
        except (KeyError, ValueError) as error:
            raise FileError(path, f"route {name}: {error}") from None
    return tuple(routes)


def write_routes(folder: Path, routes: dict[str, list[str] | dict]) -> Path | None:
    """Write ``routes.yaml`` if there is none: people edit it, so a tool never rewrites it."""
    path = Path(folder) / ROUTES_FILE
    if path.exists():
        return None
    return write_routes_file(path, routes)


def write_routes_file(path: Path, routes: dict[str, list[str] | dict]) -> Path:
    """Write a routes file: ``name: [branch, ...]``, or ``{branches: [...], stored: [...], turns:
    {...}, accelerated: [...], mode: ...}`` (only what a route has)."""

    def entry(route):
        if not isinstance(route, dict):
            return flow(list(route))
        out = {"branches": list(route["branches"])}
        if route.get("stored"):
            out["stored"] = list(route["stored"])
        if route.get("turns"):
            out["turns"] = dict(route["turns"])
        if route.get("accelerated"):
            out["accelerated"] = list(route["accelerated"])
        if route.get("mode"):
            out["mode"] = route["mode"]
        return flow(out)

    body = mapping([("routes", mapping((name, entry(route)) for name, route in routes.items()))])
    return write_yaml(path, body, ROUTES_HEADER)


def is_machine(folder: Path) -> bool:
    return (Path(folder) / MACHINE_FILE).is_file()


def read_index(folder: Path) -> dict[str, Any]:
    path = Path(folder) / MACHINE_FILE
    data = read_yaml(path)
    if not isinstance(data, dict) or "name" not in data or "branches" not in data:
        raise FileError(path, "needs name and branches")
    if data.get("format", FORMAT) != FORMAT:
        raise FileError(path, f"format {data.get('format')!r} is not {FORMAT!r}")
    return data


def load_lattice(folder: Path) -> Lattice:
    index = read_index(folder)
    branches = [str(b) for b in index["branches"]]
    return read_lattice(Path(folder), str(index["name"]), branches, index.get("root", branches[0]))


def load_machine(folder: Path) -> Machine:
    """The lattice, device description and registry in ``folder``."""
    folder = Path(folder)
    index = read_index(folder)
    lattice = load_lattice(folder)
    description = read_devices(folder, lattice)
    try:
        registry = assemble_registry(lattice, description)
    except (ValueError, KeyError) as error:
        raise FileError(folder, f"cannot assemble the registry: {error}") from None
    routes = read_routes(folder, lattice)
    beams = read_beams(folder)
    if unknown := sorted(set(beams) - {b.name for b in lattice.branches}):
        raise FileError(
            folder / BEAMS_DIR, f"beams delivered to no branch of the lattice: {', '.join(unknown)}"
        )
    ramps = read_ramps(folder)
    if unknown := sorted({r.branch for r in ramps.values()} - {b.name for b in lattice.branches}):
        raise FileError(folder / RAMPS_DIR, f"ramps of no branch of the lattice: {', '.join(unknown)}")
    pulses = read_pulses(folder)
    if unknown := sorted({p.branch for p in pulses.values()} - {b.name for b in lattice.branches}):
        raise FileError(folder / PULSES_DIR, f"pulses of no branch of the lattice: {', '.join(unknown)}")
    source = dict(index.get("source") or {})
    sources = read_sources(folder, lattice)
    return Machine(folder, lattice, description, registry, source, routes, beams, ramps, pulses, sources)


def write_machine(
    folder: Path,
    lattice: Lattice,
    description: MachineDescription | None = None,
    *,
    source: dict[str, Any] | None = None,
) -> list[Path]:
    """Write a new machine folder: machine.yaml, the lattice files and (if given) the device files."""
    folder = Path(folder)
    order = branch_order(lattice)
    written = [write_index(folder, lattice, source, order)]
    names = eic_names(assemble_registry(lattice, description)) if description is not None else None
    written += write_lattice(lattice, folder, order, names)
    if description is not None:
        written += write_devices(description, lattice, folder)
    for reserved in ("measurements", RAMPS_DIR):
        (folder / reserved).mkdir(parents=True, exist_ok=True)
    return written


def write_index(
    folder: Path, lattice: Lattice, source: dict[str, Any] | None, order: list[str] | None = None
) -> Path:
    order = order or branch_order(lattice)
    data = mapping(
        [
            ("format", FORMAT),
            ("name", lattice.name),
            ("root", lattice.branch(lattice.root_branch).name if lattice.root_branch else order[0]),
            ("branches", flow(order)),
        ]
    )
    if source:
        data["source"] = _yaml_tree(source)
    return write_yaml(folder / MACHINE_FILE, data, _MACHINE_HEADER.format(name=lattice.name))


def write_settings(
    folder: Path, name: str, settings: list[Setting], lattice: Lattice, description: str
) -> Path:
    refs = References(lattice)
    values = mapping()
    for setting in settings:
        values.setdefault(refs.ref[setting.occurrence], {})[setting.parameter] = setting.value
    data = mapping([("settings", mapping((ref, flow(v)) for ref, v in values.items()))])
    return write_yaml(
        Path(folder) / SETTINGS_DIR / f"{name}.yaml", data, _SETTINGS_HEADER.format(description=description)
    )


def update_settings(
    folder: Path,
    name: str,
    settings: list[Setting],
    lattice: Lattice,
    description: str,
    source: Mapping[str, Any] | None = None,
) -> Path:
    """Put ``settings`` into an operating mode's file, a new one with ``description``; the other values
    and the comments people wrote in it stay. ``source``: where they come from, kept in the file."""
    path = Path(folder) / SETTINGS_DIR / f"{name}.yaml"
    if not path.is_file():
        write_settings(folder, name, settings, lattice, description)
    data = read_yaml(path) or mapping()
    if data.get("settings") is None:
        data["settings"] = mapping()
    refs = References(lattice)
    for setting in settings:
        values = data["settings"].setdefault(refs.ref[setting.occurrence], flow({}))
        values[setting.parameter] = setting.value
    if source:
        data["source"] = _yaml_tree(source)
    return write_yaml(path, data)


def set_design(
    folder: Path, values: Mapping[tuple[str, str], float], lattice: Lattice | None = None
) -> list[str]:
    """Make ``values`` (occurrence id, ``Group.name``) the lattice's design, in its files.

    Each value goes into the element definition its occurrence places, edited in place so the
    file keeps its comments and layout. A definition placed more than once is refused, as the
    value would change every occurrence of it (an operating mode can set one alone). Returns
    what changed: ``<branch>/<occurrence> <parameter>: old -> new``.
    """
    folder = Path(folder)
    lattice = lattice or load_lattice(folder)
    directory = folder / LATTICE_DIR
    files = {branch: read_yaml(directory / f"{branch}.yaml") for branch in read_index(folder)["branches"]}
    touched: set[str] = set()
    changes = []
    for definition, groups in design_values(lattice, values).items():
        element = lattice.element(definition)
        where = ", ".join(
            f"{lattice.branch(b.id).name}/{o.name}"
            for b in lattice.branches
            for o in b.occurrences
            if o.element == definition
        )
        branch = next((b for b, data in files.items() if element.name in (data.get("elements") or {})), None)
        if branch is None:
            raise ValueError(f"{where}: no lattice file defines {element.name}")
        entry = files[branch]["elements"][element.name]
        for group, named in groups.items():
            if entry.get(group) is None:
                entry[group] = flow({})
            for name, value in named.items():
                old = entry[group].get(name)
                if old == value:
                    continue
                entry[group][name] = float(value)
                touched.add(branch)
                changes.append(f"{where} {group}.{name}: {old} -> {value}")
    _write_branches(folder, {branch: files[branch] for branch in touched})
    return changes


def _write_branches(folder: Path, files: Mapping[str, Any]) -> None:
    """Replace branches' lattice files, all of them or none (:func:`~.edits.edited`)."""
    if files:
        with edited(folder) as draft:
            for branch, data in files.items():
                write_yaml(draft / LATTICE_DIR / f"{branch}.yaml", data)


def set_elements(folder: Path, new: Lattice, old: Lattice | None = None) -> list[str]:
    """Make the folder's element definitions those of ``new``: its lattice with definitions changed
    (lengths, groups' fields, such as a match step's changes and the floor they move), edited in place
    as :func:`set_design` does. Anything else that differs (elements added or removed, occurrences,
    branches) is refused. Returns what changed: ``<element> <field>: old -> new``."""
    from eicvibe.domain.lattice import ChangeKind, diff

    folder = Path(folder)
    old = old or load_lattice(folder)
    changes = diff(old, new)
    if other := [c for c in changes if c.entity != "element" or c.kind is not ChangeKind.MODIFIED]:
        raise ValueError(f"only element definitions change in place, not: {other[0]}")
    directory = folder / LATTICE_DIR
    files = {branch: read_yaml(directory / f"{branch}.yaml") for branch in read_index(folder)["branches"]}
    touched: set[str] = set()
    out = []
    for change in changes:
        name = old.element(change.id).name
        branch = next((b for b, data in files.items() if name in (data.get("elements") or {})), None)
        if branch is None:
            raise ValueError(f"no lattice file defines {name}")
        entry = files[branch]["elements"][name]
        group, _, key = change.field.rpartition(".")
        if group and entry.get(group) is None:
            entry[group] = flow({})
        (entry[group] if group else entry)[key] = change.new
        touched.add(branch)
        out.append(f"{name} {change.field}: {change.old} -> {change.new}")
    _write_branches(folder, {branch: files[branch] for branch in touched})
    return out


def read_settings(folder: Path, name: str, lattice: Lattice) -> list[Setting]:
    path = Path(folder) / SETTINGS_DIR / f"{name}.yaml"
    data = read_yaml(path) or {}
    refs = References(lattice)
    return [
        Setting(refs.occurrence(ref, path, "settings"), str(parameter), float(value))
        for ref, values in (data.get("settings") or {}).items()
        for parameter, value in values.items()
    ]


def mode_names(folder: Path) -> list[str]:
    """A machine folder's operating modes: its settings/<mode>.yaml files."""
    return sorted(p.stem for p in (Path(folder) / SETTINGS_DIR).glob("*.yaml"))


def mode_values(
    folder: Path, mode: str | None, lattice: Lattice, branches: Iterable[str] | None = None
) -> dict[tuple[str, str], float]:
    """An operating mode's settings, by (occurrence id, parameter); none for no mode (the lattice's own).
    With ``branches`` (names or ids), only theirs: what a run of those branches takes. A ValueError where
    the folder has no such mode."""
    if mode is None:
        return {}
    if mode not in (modes := mode_names(folder)):
        raise ValueError(f"no operating mode {mode} in {folder} (modes: {', '.join(modes) or 'none'})")
    values = {(s.occurrence, s.parameter): s.value for s in read_settings(folder, mode, lattice)}
    if branches is None:
        return values
    inside = {lattice.layout(b).id for b in branches}
    return {k: v for k, v in values.items() if lattice.placement(k[0]).branch_id in inside}


def source_files(folder: Path) -> list[Path]:
    """Every file people edit in a machine folder, in a stable order: not build/, nor what is hidden (a git
    repository's own files, .gitignore, .DS_Store)."""
    folder = Path(folder)
    found = []
    for directory, inside, names in folder.walk():
        inside[:] = [d for d in inside if not d.startswith(".") and (directory != folder or d != BUILD_DIR)]
        found += [directory / n for n in names if not n.startswith(".")]
    return sorted(p for p in found if p.is_file())


def check_machine(folder: Path) -> list[str]:
    """Problems with a machine folder; empty when it loads and every reference resolves."""
    machine = load_machine(folder)
    problems = [f"lattice: {d}" for d in machine.lattice.diagnose()]
    problems += [f"registry: {p}" for p in machine.registry.check_against(machine.lattice)]
    problems += [f"power: {p}" for p in machine.registry.power_problems(machine.lattice)]
    for ramp in machine.ramps.values():
        found = ramp_problems(ramp, machine.lattice)
        if ramp.branch in {b.name for b in machine.lattice.branches}:
            found += ramp_rf_problems(ramp, machine.lattice, machine.registry)
        problems += [f"ramps: {p}" for p in found]
    problems += [
        f"pulses: {p}"
        for pulses in machine.pulses.values()
        for p in pulse_problems(pulses, machine.lattice, machine.routes)
    ]
    problems += [f"settings: {p}" for p in mode_problems(folder, machine)]
    problems += [f"import: {p}" for p in recipe_problems(folder, machine.lattice)]
    problems += [f"tasks: {p}" for p in task_problems(folder, machine)]
    problems += [f"sources: {p}" for p in source_problems(folder, machine)]
    stale = [c for c in update_names(folder, machine, write=False) if c.startswith("eic ")]
    if stale:
        problems.append(
            f"names: {len(stale)} EIC names in the lattice files differ from naming.yaml's rules "
            f"(`eicvibe build` updates them), e.g. {stale[0]}"
        )
    return problems


def mode_problems(folder: Path, machine: Machine) -> list[str]:
    """What is wrong with a folder's operating modes: a file that is not one, values its supplies cannot
    give, or a mode a route is run with that the folder does not have."""
    problems = []
    for mode in mode_names(folder):
        if mode == DESIGN:
            problems.append(f"{mode}: the name means the lattice's own settings; give the mode another")
        try:
            values = mode_values(folder, mode, machine.lattice)
        except FileError as error:
            problems.append(str(error))
            continue
        problems += [f"{mode}: {p}" for p in machine.registry.power_problems(machine.lattice, values=values)]
    return problems + [
        f"route {r.name} is run in mode {r.mode}, which has no {SETTINGS_DIR}/{r.mode}.yaml"
        for r in machine.routes
        if r.mode is not None and r.mode not in mode_names(folder)
    ]


def task_problems(folder: Path, machine: Machine) -> list[str]:
    """What keeps a folder's commissioning tasks (ADR 0021) from running: a file that is not one, or
    a branch, beam, pulse file or ramp it names that the folder does not have."""
    from .tasks import read_task, task_bpms, task_names

    problems = []
    branches = {b.name for b in machine.lattice.branches}
    for name in task_names(folder):
        try:
            task = read_task(Path(folder), name)
        except FileError as error:
            problems.append(str(error))
            continue
        problems += [f"{name}: no branch {b}" for b in task.branches if b not in branches]
        if task.beam.delivered and task.beam.delivered not in machine.beams:
            problems.append(f"{name}: no beams/{task.beam.delivered}")
        for which in (task.injection, task.extraction):
            if which is not None and which.pulses not in machine.pulses:
                problems.append(f"{name}: no pulses/{which.pulses}.yaml")
        if task.ramp and task.ramp not in machine.ramps:
            problems.append(f"{name}: no ramps/{task.ramp}")
        if task.mode and task.mode != DESIGN and task.mode not in mode_names(folder):
            problems.append(f"{name}: no {SETTINGS_DIR}/{task.mode}.yaml")
        if task.diagnostics.bpms and not [p for p in problems if p.startswith(f"{name}: no branch")]:
            try:  # what it asks of its BPMs, against what they offer (ADR 0022)
                task_bpms(task, machine.lattice, machine.description)
            except ValueError as error:
                problems.append(f"{name}: {error}")
    return list(dict.fromkeys(problems))


def recipe_problems(folder: Path, lattice: Lattice) -> list[str]:
    """What is wrong with a folder's import recipe (ADR 0020): a file that is not one, or branches it
    makes that the lattice files do not have. None without a recipe."""
    from .recipe import read_recipe

    try:
        recipe = read_recipe(Path(folder))
    except FileError as error:
        return [str(error)]
    if recipe is None:
        return []
    present = {b.name for b in lattice.branches}
    made = set(recipe.branches) | (
        {recipe.preinjector.branches.main, recipe.preinjector.branches.gun, recipe.preinjector.branches.spin}
        if recipe.preinjector is not None
        else set()
    )
    return [f"it makes branch {b}, which the lattice files do not have" for b in sorted(made - present)]


def eic_names(registry: MachineRegistry) -> dict[str, str]:
    """EIC names of the lattice's occurrences, by occurrence id (a shared magnet's at each traversal)."""
    return {occurrence: slot.name for slot in registry.slots for occurrence in slot.occurrences}


def update_names(folder: Path, machine: Machine | None = None, *, write: bool = True) -> list[str]:
    """Bring the lattice files' ``eic`` names to naming.yaml's rules, and drop ids only occurrences need.

    Edits the files in place, keeping their comments and layout; returns what changed (or, without
    ``write``, what would): ``eic <branch>/<name>: old -> new`` and ``ids <file>: removed n``.
    """
    folder = Path(folder)
    machine = machine or load_machine(folder)
    names = eic_names(machine.registry)
    directory = folder / LATTICE_DIR
    changes: list[str] = []
    for branch in read_index(folder)["branches"]:
        path = directory / f"{branch}.yaml"
        data = read_yaml(path)
        edited = removed = 0
        if "id" in data:
            del data["id"]
            removed += 1
        for entry in (data.get("elements") or {}).values():
            if isinstance(entry, dict) and "id" in entry:
                del entry["id"]
                removed += 1
        if _old_header(data, str(branch), machine.lattice.name):
            data.ca.comment = None
            data.yaml_set_start_comment(_BRANCH_HEADER.format(branch=branch, lattice=machine.lattice.name))
            edited += 1
        drifts = 0
        for entry in data.get("line") or []:
            placed = machine.lattice.placement(str(entry["name"]), branch=str(branch))
            if placed.kind is ElementKind.DRIFT and "id" in entry:
                del entry["id"]
                drifts += 1
            wanted = names.get(placed.id)
            have = entry.get("eic")
            if have == wanted:
                continue
            changes.append(f"eic {branch}/{entry['name']}: {have or '(none)'} -> {wanted or '(none)'}")
            edited += 1
            if wanted is None:
                del entry["eic"]
            elif "eic" in entry:
                entry["eic"] = wanted
            else:
                entry.insert(1, "eic", wanted)
        if removed:
            changes.append(
                f"ids {path.relative_to(folder)}: removed {removed} (definitions and branches go by name)"
            )
        if drifts:
            changes.append(f"ids {path.relative_to(folder)}: removed {drifts} of drifts (they go by name)")
        if write and (edited or removed or drifts):
            write_yaml(path, data)
    shared = directory / SHARED_FILE
    if shared.exists():
        data = read_yaml(shared) or {}
        removed = 0
        for entry in data.values():
            if isinstance(entry, dict) and "id" in entry:
                del entry["id"]
                removed += 1
        if removed:
            changes.append(f"ids {shared.relative_to(folder)}: removed {removed} (components go by name)")
            if write:
                write_yaml(shared, data)
    return changes


def _old_header(data: Any, branch: str, lattice: str) -> bool:
    """Whether a branch file still starts with a header the tools wrote before, unedited."""
    comment = getattr(getattr(data, "ca", None), "comment", None)
    tokens = comment[1] if comment and len(comment) > 1 and comment[1] else []
    text = "".join(t.value for t in tokens)
    return any(
        text == "".join(f"# {line}\n" for line in old.format(branch=branch, lattice=lattice).splitlines())
        for old in OLD_BRANCH_HEADERS
    )


def build_machine(folder: Path) -> dict[str, Path]:
    """Write build/lattice.json, build/registry.json and build/manifest.json from the source files.

    First brings the lattice files' EIC names up to date (:func:`update_names`).
    """
    folder = Path(folder)
    update_names(folder)
    machine = load_machine(folder)
    out = folder / BUILD_DIR
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "lattice": out / "lattice.json",
        "registry": out / "registry.json",
        "manifest": out / "manifest.json",
    }
    paths["lattice"].write_text(machine.lattice.to_json(indent=1) + "\n")
    registry = machine.registry.model_dump_json(indent=1)
    paths["registry"].write_text(registry + "\n")
    manifest = {
        "machine": machine.lattice.name,
        "lattice_digest": machine.lattice.digest,
        "registry_sha256": hashlib.sha256(registry.encode()).hexdigest(),
        "eicvibe_version": version("eicvibe"),
        "files": {
            str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source_files(folder)
        },
        "source": machine.source,
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=1) + "\n")
    return paths


def _yaml_tree(value: Any) -> Any:
    if isinstance(value, dict):
        small = all(not isinstance(v, dict | list) for v in value.values())
        return flow(value) if small else mapping((k, _yaml_tree(v)) for k, v in value.items())
    if isinstance(value, list):
        return block(_yaml_tree(v) for v in value)
    return value
