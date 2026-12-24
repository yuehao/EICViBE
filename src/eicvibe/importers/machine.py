"""A machine folder from its designers' files, by its recipe (``import.yaml``, ADR 0020).

The recipe (:mod:`eicvibe.store.recipe`) says which design file makes which branch, how the
branches join, what the files leave out or give wrong, and how the device files start. This module
follows it and knows no machine:

- :func:`assemble`: each branch imported (MAD-X, :mod:`.madx`), cut, joined by forks and septa,
  corrected; the preinjector from its survey and deck (ADR 0012);
- :func:`write_new_machine` writes a folder the first time: lattice, naming and device files, beams
  and ramps; :func:`update_machine` compares a fresh import with the lattice files and, asked to,
  replaces them, keeping ids by name (ADR 0005);
- :func:`describe`: the naming and device files a folder starts with.

A septum is one magnet a ring and its lines pass (ADR 0018). The lines' beams cross its faces
``offset`` outside the stored orbit along each face's angle: a patch after the injection traversal
and one before the extraction traversal carry that, so the floor plan puts the lines where they are,
the loops close and a beam tracked down a line lands where the real one does. Its driven
traversals state their field (``Kn0``, not the reference field), so that a supply at 0 A means no
field; its knife is an aperture on each traversal, from each beam's side.
"""

import fnmatch
import itertools
import math
import re
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from types import MappingProxyType

from eicvibe.domain.lattice import (
    SPECIES,
    BranchKind,
    Change,
    ElementKind,
    Lattice,
    LatticeBuilder,
    PlacedElement,
    adopt_ids,
    derived_id,
    diff,
)
from eicvibe.domain.machine import (
    MachineDescription,
    NamingArea,
    NamingRepository,
    RampProfile,
    SharedMagnet,
    default_repository,
    describe_machine,
)
from eicvibe.domain.machine.generate import NOT_BPMS
from eicvibe.geometry.floor import Frame, floor_geometry, rotation_y
from eicvibe.store import (
    FileError,
    Setting,
    edited,
    load_lattice,
    mode_names,
    mode_values,
    update_names,
    update_settings,
    write_machine,
)
from eicvibe.store.beams import DeliveredBeam, file_source, with_optics, write_beam
from eicvibe.store.device_files import add_bpms, rename_references
from eicvibe.store.lattice_files import write_lattice
from eicvibe.store.machine import write_index
from eicvibe.store.ramps import write_ramp
from eicvibe.store.recipe import (
    IMPORT_FILE,
    FloorTie,
    Fork,
    InPlace,
    MarkerAfter,
    Place,
    Recipe,
    Septum,
    designs_folder,
    read_recipe,
)

from .madx import ImportNote

#: The patches a septum adds, at the line's side of each traversal.
INJECTION_PATCH, EXTRACTION_PATCH = "injection_offset", "extraction_offset"


@dataclass(frozen=True)
class Assembled:
    """A machine's lattice as its recipe makes it, and how it was made."""

    lattice: Lattice
    notes: tuple[ImportNote, ...]
    sources: Mapping[str, Path]
    """Every design file read, by role."""
    madx_version: str
    names: Mapping[tuple[str, str], str] = field(default_factory=lambda: MappingProxyType({}))
    """EIC names the design files give, by (branch, occurrence name)."""


def recipe_of(folder: str | Path) -> Recipe:
    """A machine folder's recipe; FileError where it has none."""
    folder = Path(folder)
    recipe = read_recipe(folder)
    if recipe is None:
        raise FileError(
            folder / IMPORT_FILE, "no import recipe: write one to import the design files (ADR 0020)"
        )
    return recipe


def assemble(
    folder: str | Path, recipe: Recipe | None = None, *, workdir: str | Path | None = None
) -> Assembled:
    """The lattice the recipe of the machine folder ``folder`` makes from its design files.

    MAD-X runs in ``workdir``, by default a temporary directory, so that the scripts' output does not
    land beside the design files.
    """
    from .madx import import_madx

    folder = Path(folder)
    recipe = recipe or recipe_of(folder)
    designs = designs_folder(folder, recipe)
    with tempfile.TemporaryDirectory(prefix="eicvibe-import-") as scratch:
        run_in = workdir or scratch
        imports = {
            key: import_madx(
                designs / source.file,
                kind=BranchKind.PERIODIC if source.kind == "ring" else BranchKind.LINAC,
                name=key,
                workdir=run_in,
            )
            for key, source in recipe.branches.items()
        }

    counter = itertools.count()
    builder = LatticeBuilder(
        recipe.name, ids=lambda prefix: derived_id(prefix, recipe.name, "assembly", str(next(counter)))
    )
    for key, result in imports.items():
        builder.include(result.lattice, prefix=f"{key}.")
        builder.update_branch(f"{key}.{result.lattice.branches[0].name}", name=key)
    for key, source in recipe.branches.items():
        if source.end_at is not None:
            _cut_after(builder, key, source.end_at)
        if source.start_after is not None:
            _cut_through(builder, key, source.start_after)
    pre = _preinjector(designs, recipe) if recipe.preinjector is not None else None
    if pre is not None:
        builder.include(pre.lattice)
    for connection in recipe.connections:
        if connection.fork is not None:
            _fork(builder, connection.fork)
        else:
            _septum(builder, connection.septum)
    _drop_unplaced(builder)

    draft = builder.build()
    for key, source in recipe.branches.items():
        start = draft.layout(key).placements[0]
        if source.initial is not None:
            builder.update_element(start.definition.id, **_bmad_beginning(designs / source.initial))
        if source.energy is not None:
            reference = start.element.ReferenceP
            mass = SPECIES[reference.species_ref].mass
            momentum = math.sqrt((source.energy - mass) * (source.energy + mass))
            builder.update_element(
                start.definition.id,
                ReferenceP={"species_ref": reference.species_ref, "pc_ref": momentum, "E_tot_ref": None},
            )
        if source.rf_voltage is not None:
            cavities = [p for p in draft.layout(key).placements if p.kind is ElementKind.RFCAVITY]
            for definition in {p.definition.id for p in cavities}:
                builder.update_element(definition, RFP={"voltage": source.rf_voltage / len(cavities)})
    correct(builder, draft, recipe.elements)
    for change in recipe.in_place:
        fit_in_place(builder, change)
    lattice = builder.build()
    if recipe.floor is not None:
        lattice = _floor_from(builder, lattice, recipe.floor)

    notes = tuple(note for result in imports.values() for note in result.notes)
    read = {key: (designs / s.file).resolve() for key, s in recipe.branches.items()}
    read |= {
        f"{key}_initial": (designs / s.initial).resolve() for key, s in recipe.branches.items() if s.initial
    }
    madx = next(iter(imports.values())).madx_version
    if pre is None:
        return Assembled(lattice, notes, read, madx)
    return Assembled(lattice, notes + pre.notes, read | pre.files, madx, MappingProxyType(pre.names))


def correct(
    builder: LatticeBuilder, lattice: Lattice, elements: Mapping[str, Mapping], where: str = ""
) -> None:
    """Change the element definitions of ``lattice`` (in ``builder``) as ``elements`` says: by name or
    pattern, the groups (or ``length``, ``tags``) to set. ``where``: the recipe's section, for errors."""
    names = [e.name for e in lattice.elements]
    for pattern, groups in elements.items():
        matched = fnmatch.filter(names, pattern)
        if not matched:
            raise ValueError(f"{IMPORT_FILE}: {where or 'elements'}: {pattern!r} matches no element")
        for name in matched:
            builder.update_element(name, **groups)


def fit_in_place(builder: LatticeBuilder, change: InPlace) -> None:
    """Give elements another length about their middles, or take them out, with every other element where
    it is: the drifts beside each take the difference (the one before it, where it is taken out).

    A drift placed elsewhere too gets a definition of its own here, named as its occurrence."""
    lattice = builder.build()
    where = f"{IMPORT_FILE}: in_place: {change.elements}"
    matched = {e.id for e in lattice.elements if fnmatch.fnmatchcase(e.name, change.elements)}
    if not matched:
        raise ValueError(f"{where} matches no element")
    placed = Counter(o.element for b in lattice.branches for o in b.occurrences)
    drifts: dict[str, tuple[str, PlacedElement, float]] = {}  # by occurrence: two magnets may share one

    def take(branch: str, magnet: PlacedElement, beside: PlacedElement | None, by: float) -> None:
        if beside is None or beside.kind is not ElementKind.DRIFT:
            raise ValueError(f"{where}: {branch}/{magnet.name} has no drift beside it to take the difference")
        _, _, before = drifts.get(beside.id, (branch, beside, 0.0))
        drifts[beside.id] = (branch, beside, before + by)

    for branch in lattice.branches:
        line = lattice.layout(branch.id).placements
        for k, magnet in enumerate(line):
            if magnet.definition.id not in matched:
                continue
            before = line[k - 1] if k else None
            if change.remove:
                take(branch.name, magnet, before, magnet.length)
                builder.remove(magnet.id)
                continue
            half = (magnet.length - change.length) / 2
            take(branch.name, magnet, before, half)
            take(branch.name, magnet, line[k + 1] if k + 1 < len(line) else None, half)
    for branch_name, drift, by in drifts.values():
        length = round(drift.length + by, 12)
        if length < 0:
            raise ValueError(f"{where}: no room: {branch_name}/{drift.name} is {-length * 1e3:.3g} mm short")
        definition = drift.definition
        if placed[definition.id] == 1:
            builder.update_element(definition.id, length=length)
            continue
        groups = definition.model_dump(exclude={"id", "name", "kind", "length", "tags"}, exclude_none=True)
        own = f"{branch_name}.{drift.name}"
        builder.define(own, definition.kind, length=length, tags=definition.tags, **groups)
        builder.update_occurrence(drift.id, element=own)
        placed[definition.id] -= 1
    for element in matched:
        if change.remove:
            builder.remove_element(element)
        else:
            builder.update_element(element, length=change.length)


def on_floor(lattice: Lattice, recipe: Recipe) -> Lattice:
    """``lattice`` placed on the floor again as the recipe says (``floor``), after its lengths changed."""
    if recipe.floor is None:
        return lattice
    return _floor_from(LatticeBuilder.from_lattice(lattice), lattice, recipe.floor)


def _floor_from(builder: LatticeBuilder, lattice: Lattice, floor: str | FloorTie) -> Lattice:
    """The lattice with its first branch's start placed as the recipe's ``floor`` says: back from a
    branch through the forks, so that the branch stays where its design file puts it (a ring, when a
    line to it changes); or so that an element's exit is where a :class:`FloorTie` says."""
    root = lattice.branch(lattice.root_branch)
    if isinstance(floor, FloorTie):
        start = _tied_start(lattice, floor)
    else:
        if floor not in {b.name for b in lattice.branches}:
            raise ValueError(f"{IMPORT_FILE}: floor: no branch {floor!r}")
        if root.name == floor:
            return lattice
        builder.set_root(floor)
        start = floor_geometry(builder.build()).branches[root.id].frames[0].entrance
        builder.set_root(root.name)
    theta, phi, psi = start.angles
    x, y, z = (round(v, 9) for v in start.r)
    placed = {"x": x, "y": y, "z": z, "theta": round(theta, 12), "phi": round(phi, 12), "psi": round(psi, 12)}
    builder.update_element(lattice.layout(root.name).placements[0].definition.id, FloorP=placed)
    return builder.build()


def _tied_start(lattice: Lattice, tie: FloorTie) -> Frame:
    """The first branch's start such that the exit of element ``tie.at`` is where ``tie`` says: the
    machine as it is placed now, moved as one body."""
    placed = [
        p for b in lattice.branches for p in lattice.layout(b.id).placements if p.definition.name == tie.at
    ]
    if len(placed) != 1:
        raise ValueError(
            f"{IMPORT_FILE}: floor: {tie.at!r} "
            + ("is no element" if not placed else f"is placed {len(placed)} times, not once")
        )
    [element] = placed
    geometry = floor_geometry(lattice)
    here = geometry.branches[element.branch_id].frames[element.index].exit
    there = Frame.from_angles((tie.x, tie.y, tie.z), tie.theta, tie.phi, tie.psi)
    move = there.compose(here.inverse())
    return move.compose(geometry.branches[lattice.root_branch].frames[0].entrance)


def stage_bmad(folder: str | Path, recipe: Recipe | None = None, *, tools=None) -> dict:
    """Stage the recipe's Bmad designs as the MAD-X files its branches and modes read, through Bmad's own
    writer, corrected (ADR 0002). Returns each conversion, by Bmad file."""
    from .bmad import bmad_to_madx

    folder = Path(folder)
    recipe = recipe or recipe_of(folder)
    designs = designs_folder(folder, recipe)
    conversions = {}
    modes = [strengths for mode in recipe.modes.values() for strengths in mode.strengths]
    for source in (*recipe.branches.values(), *modes):
        if source.bmad is not None:
            (designs / source.file).parent.mkdir(parents=True, exist_ok=True)
            conversions[source.bmad] = bmad_to_madx(designs / source.bmad, designs / source.file, tools=tools)
    return conversions


# -- the naming and device files ------------------------------------------------------------------


def describe(
    assembled: Assembled | Lattice, recipe: Recipe, ramps: Iterable[RampProfile] = ()
) -> MachineDescription:
    """The naming rules and devices a folder starts with: the recipe's areas, series and shared magnets.

    Every magnet is on a power circuit; the kinds of a branch's ``series`` are wired in strings
    (magnets of the same length and design strength share a supply), others have their own. A
    shared magnet is named once, at its home traversal, and its supply sets its driven traversals'
    field (a septum's, by default). Device ids do not depend on the names.
    """
    lattice = assembled.lattice if isinstance(assembled, Assembled) else assembled
    given = assembled.names if isinstance(assembled, Assembled) else {}
    branches = {
        b.name: (
            (
                NamingArea(
                    prefix=recipe.devices.areas[b.name], start=0.0, end=lattice.layout(b.name).length + 1.0
                ),
            )
            if b.name in recipe.devices.areas
            else None
        )
        for b in lattice.branches
    }
    septa = {c.septum.name: c.septum for c in recipe.connections if c.septum is not None}
    components = {c.name for c in lattice.shared_components}
    shared = {
        name: SharedMagnet(
            home=spec.home,
            driven=spec.driven or (septa[name].driven if name in septa else ()),
            abbreviation=spec.abbreviation,
        )
        for name, spec in recipe.devices.shared.items()
        if name in components
    }
    return describe_machine(
        lattice,
        branches,
        series=dict(recipe.devices.series),
        shared=shared,
        names={lattice.placement(n, branch=b).id: eic for (b, n), eic in given.items()},
        ramps=ramps,
    )


def repository(recipe: Recipe) -> NamingRepository:
    """The naming repository, with the recipe's area prefixes and device abbreviations: with it,
    :meth:`~eicvibe.domain.machine.MachineRegistry.naming_problems` reports only what is not
    temporary by choice."""
    return default_repository().extended(
        areas=recipe.devices.areas.values(),
        devices=recipe.devices.abbreviations,
        note=f"{recipe.name}'s import recipe: area prefixes and device abbreviations",
    )


# -- beams and ramps ------------------------------------------------------------------------------


def delivered_beams(
    folder: str | Path, lattice: Lattice, recipe: Recipe | None = None
) -> list[DeliveredBeam]:
    """The beams the recipe delivers at branch starts, about each branch's reference momentum, with their
    own optics or carried to the branch's initial ones (``optics: branch``)."""
    from .parmela import read_distribution

    folder = Path(folder)
    recipe = recipe or recipe_of(folder)
    designs = designs_folder(folder, recipe)
    beams = []
    for branch, source in recipe.beams.items():
        start = lattice.initial_conditions(lattice.layout(branch).id)
        reference = start.reference
        path = designs / source.parmela
        particles = read_distribution(path, reference_pc=reference.pc_ref, species=reference.species_ref)
        notes = {"code": source.note}
        if source.optics == "branch":
            particles = with_optics(particles, start.twiss)
            notes["optics"] = "carried from the particles' own to the branch's initial optics (import.yaml)"
        beams.append(
            DeliveredBeam(
                branch,
                particles,
                source.charge,
                reference.pc_ref,
                file_source(path, folder, **notes),
            )
        )
    return beams


def ramps(folder: str | Path, recipe: Recipe | None = None) -> list[RampProfile]:
    """The rings' ramps the recipe reads from parameter databases (ADR 0013)."""
    from .rcs_database import read_rcs_ramp

    folder = Path(folder)
    recipe = recipe or recipe_of(folder)
    designs = designs_folder(folder, recipe)
    return [
        read_rcs_ramp(
            designs / r.workbook,
            energy_sheet=r.energy_sheet,
            rf_sheet=r.rf_sheet,
            rf_by=r.rf_by,
            branch=r.branch,
            name=name,
            folder=folder,
        )
        for name, r in recipe.ramps.items()
    ]


# -- the operating modes the designers give ---------------------------------------------------------


def mode_settings(
    folder: str | Path, lattice: Lattice, recipe: Recipe | None = None
) -> dict[str, list[Setting]]:
    """The operating modes the recipe takes from design files, by name: the strengths each file gives the
    magnets of a branch of ``lattice`` (their Kn and Ks), by the names both have. A magnet of another
    kind or length than the branch's is refused: the file is another line's."""
    from .madx import import_madx

    folder = Path(folder)
    recipe = recipe or recipe_of(folder)
    designs = designs_folder(folder, recipe)
    out: dict[str, list[Setting]] = {}
    for mode, source in recipe.modes.items():
        found = out[mode] = []
        for given in source.strengths:
            where = f"{IMPORT_FILE}: modes: {mode}: {given.file}"
            with tempfile.TemporaryDirectory(prefix="eicvibe-import-") as scratch:
                design = import_madx(
                    designs / given.file, kind=BranchKind.LINAC, name=given.branch, workdir=scratch
                ).lattice
            magnets = [
                p
                for p in design.layout(design.branches[0].id).placements
                if fnmatch.fnmatchcase(p.name, given.names) and p.kind is not ElementKind.DRIFT
            ]
            if not magnets:
                raise ValueError(f"{where}: {given.names!r} matches no magnet of it")
            for magnet in magnets:
                try:
                    ours = lattice.placement(magnet.name, branch=given.branch)
                except KeyError:
                    raise ValueError(f"{where}: {given.branch} has no {magnet.name}") from None
                if ours.kind is not magnet.kind or not math.isclose(ours.length, magnet.length, abs_tol=1e-9):
                    raise ValueError(
                        f"{where}: its {magnet.name} is a {magnet.kind.value} of {magnet.length:g} m, "
                        f"{given.branch}'s a {ours.kind.value} of {ours.length:g} m"
                    )
                theirs, design_ = _strengths(magnet), _strengths(ours)
                found += [
                    Setting(ours.id, f"MagneticMultipoleP.{name}", theirs.get(name, 0.0))
                    for name in sorted(theirs.keys() | design_.keys())
                ]
    return out


def _strengths(placed: PlacedElement) -> dict[str, float]:
    """A magnet's multipole strengths that are not zero, by name (Kn1, Ks0L, ...)."""
    group = placed.element.MagneticMultipoleP
    given = group.model_dump(exclude_none=True) if group is not None else {}
    return {k: v for k, v in given.items() if re.fullmatch(r"K[ns]\d+L?", k) and v}


def write_modes(
    folder: str | Path, lattice: Lattice, recipe: Recipe, draft: Path | None = None
) -> list[Path]:
    """Put the operating modes the recipe takes from design files into settings/<mode>.yaml of the machine
    folder ``folder``, or of ``draft``, a copy of it being edited: what people set there beside them stays."""
    designs = designs_folder(folder, recipe)
    return [
        update_settings(
            Path(draft or folder),
            mode,
            settings,
            lattice,
            recipe.modes[mode].description or f"The {mode} mode, from the design files (import.yaml).",
            source={
                s.branch: file_source(designs / (s.bmad or s.file), folder)
                for s in recipe.modes[mode].strengths
            },
        )
        for mode, settings in mode_settings(folder, lattice, recipe).items()
    ]


def mode_changes(folder: str | Path, lattice: Lattice, recipe: Recipe) -> list[str]:
    """How settings/<mode>.yaml differ from the design files the recipe takes the modes from, a line each."""
    changes = []
    for mode, settings in mode_settings(folder, lattice, recipe).items():
        now = mode_values(folder, mode, lattice) if mode in mode_names(folder) else {}
        for setting in settings:
            old = now.get((setting.occurrence, setting.parameter))
            if old != setting.value:
                placed = lattice.placement(setting.occurrence)
                where = f"{lattice.branch(placed.branch_id).name}/{placed.name}"
                was = "not there" if old is None else old
                changes.append(f"mode {mode}: {where} {setting.parameter}: {was} -> {setting.value}")
    return changes


# -- the machine folder ---------------------------------------------------------------------------


def machine_source(assembled: Assembled, folder: str | Path) -> dict:
    """Where the lattice came from, for machine.yaml: importer, MAD-X, each file read (relative to the
    machine folder) and its SHA-256."""
    return {
        "importer": "eicvibe.importers.machine",
        "eicvibe": version("eicvibe"),
        "madx": assembled.madx_version,
        "files": {role: file_source(path, folder) for role, path in assembled.sources.items()},
        "notes": dict(Counter(f"{n.severity.value}: {n.code}" for n in assembled.notes)),
    }


def write_new_machine(
    folder: str | Path,
    assembled: Assembled,
    recipe: Recipe | None = None,
    description: MachineDescription | None = None,
) -> list[Path]:
    """Write a machine folder the first time: lattice, naming and device files (:func:`describe`), the
    beams the recipe delivers and its rings' ramps. From then on people edit them, and
    :func:`update_machine` touches only the lattice files. All of it is written, or none
    (:func:`~eicvibe.store.edits.edited`): an import that fails can be run again."""
    folder = Path(folder)
    recipe = recipe or recipe_of(folder)
    profiles = ramps(folder, recipe)
    with edited(folder) as draft:
        written = write_machine(
            draft,
            assembled.lattice,
            description or describe(assembled, recipe, profiles),
            source=machine_source(assembled, folder),
        )
        for beam in delivered_beams(folder, assembled.lattice, recipe):
            written += write_beam(draft, beam)
        for ramp in profiles:
            written += write_ramp(draft, ramp)
        written += write_modes(folder, assembled.lattice, recipe, draft)
    return [folder / path.relative_to(draft) for path in written]


def update_machine(
    folder: str | Path,
    assembled: Assembled,
    *,
    write: bool = False,
    devices: bool = False,
    given: Mapping[tuple[str, str], str] | None = None,
) -> tuple[Change, ...]:
    """What a fresh import changes in ``folder``'s lattice files; with ``write``, apply it.

    The import keeps the ids of every element, occurrence and branch whose name it keeps, or that it
    only renamed (:func:`renamed_occurrences`), so devices stay attached. ``given`` says which
    occurrences the design renamed that this cannot see, ``(branch, new name)`` to the old name: a line
    renumbered, whose old names are now other magnets'. Writing replaces the lattice files and the
    provenance in machine.yaml; naming, device, settings and route files are left as people edited
    them, unless ``devices``: then their references follow the renamed occurrences, and instruments
    the import adds become BPMs (:func:`update_devices`).

    All of it is written, or none (:func:`~eicvibe.store.edits.edited`). A FileError says what the new
    lattice files would leave without its magnet: edit that file for them first, then import again.
    """
    folder = Path(folder)
    old = load_lattice(folder)
    renamed = renamed_occurrences(old, assembled.lattice)
    renamed |= _checked(folder, old, assembled.lattice, given or {})
    new = adopt_ids(assembled.lattice, old, renamed)
    changes = diff(old, new)
    if write:
        with edited(folder) as draft:
            if devices:
                update_devices(draft, old, new, renamed)
            write_index(draft, new, machine_source(assembled, folder))
            write_lattice(new, draft)
            update_names(draft)  # the EIC names, by the naming files people keep
    return changes


def _checked(
    folder: Path, old: Lattice, new: Lattice, renamed: Mapping[tuple[str, str], str]
) -> Mapping[tuple[str, str], str]:
    """The renamed occurrences an import is given: both names there, of one kind, each once."""
    for (branch, name), was in renamed.items():
        kinds = []
        for lattice, wanted, which in ((old, was, "the folder"), (new, name, "the import")):
            try:
                kinds.append(lattice.placement(wanted, branch=branch).kind)
            except KeyError:
                raise FileError(folder, f"renamed: {which} has no {branch}/{wanted}") from None
        if kinds[0] is not kinds[1]:
            raise FileError(
                folder, f"renamed: {branch}/{was} is a {kinds[0].value}, {branch}/{name} a {kinds[1].value}"
            )
    twice = [k for k, n in Counter((branch, was) for (branch, _), was in renamed.items()).items() if n > 1]
    if twice:
        raise FileError(folder, f"renamed: {'/'.join(twice[0])} has two new names")
    return renamed


def renamed_occurrences(old: Lattice, new: Lattice) -> dict[tuple[str, str], str]:
    """Occurrences ``new`` has under another name than ``old``: ``(branch, new name)`` to the old name.

    An occurrence is the same when it is of the same kind and length and ends at the same place in
    the same branch, and only its name differs (drifts aside, whose names follow the elements around
    them).
    """

    def unnamed(lattice: Lattice, others: Lattice) -> dict[tuple, str]:
        out = {}
        branches = {b.name for b in others.branches}
        for branch in lattice.branches:
            if branch.name not in branches:
                continue
            names = {p.name for p in others.layout(branch.name).placements}
            for placed in lattice.layout(branch.name).placements:
                if placed.name in names or placed.kind is ElementKind.DRIFT:
                    continue
                key = (branch.name, placed.kind, round(placed.length, 9), round(placed.s_exit, 6))
                out[key] = placed.name
        return out

    before, after = unnamed(old, new), unnamed(new, old)
    return {(key[0], name): before[key] for key, name in after.items() if key in before}


def update_devices(
    folder: str | Path, old: Lattice, new: Lattice, renamed: Mapping[tuple[str, str], str]
) -> list[Path]:
    """Keep the device files on the lattice: references follow ``renamed``, new instruments become BPMs
    (those tagged as other instruments aside: ``NOT_BPMS``).

    Everything else people wrote in the naming and device files stays. Returns the files changed.
    """
    folder = Path(folder)
    changed = rename_references(folder, {f"{b}/{was}": f"{b}/{name}" for (b, name), was in renamed.items()})
    instruments = {
        (branch.name, p.name)
        for branch in old.branches
        for p in old.layout(branch.name).placements
        if p.kind is ElementKind.INSTRUMENT
    }
    added = [
        f"{branch.name}/{p.name}"
        for branch in new.branches
        for p in new.layout(branch.name).placements
        if p.kind is ElementKind.INSTRUMENT
        and not NOT_BPMS & set(p.element.tags)
        and (branch.name, p.name) not in instruments
        and (branch.name, p.name) not in renamed
    ]
    if added and (path := add_bpms(folder, added, [b.name for b in new.branches])):
        changed.append(path)
    return changed


# -- joining --------------------------------------------------------------------------------------


def _place(builder: LatticeBuilder, branch: str, place: Place | None) -> str | None:
    """An occurrence's name in ``branch``."""
    if place is None or isinstance(place, str):
        return place
    assert isinstance(place, MarkerAfter)
    return _marker_after(builder.build(), branch, f"{branch}.{place.marker_after}")


def _fork(builder: LatticeBuilder, fork: Fork) -> None:
    builder.add_fork(
        fork.source,
        fork.to,
        to=_place(builder, fork.to, fork.at),
        to_side=fork.side,
        after=_place(builder, fork.source, fork.after),
        before=_place(builder, fork.source, fork.before),
    )


def _traversal(where: str) -> tuple[str, str]:
    branch, _, name = where.partition("/")
    if not name:
        raise ValueError(f"{IMPORT_FILE}: a septum's traversal is branch/occurrence, not {where!r}")
    return branch, name


def _septum(builder: LatticeBuilder, septum: Septum) -> None:
    """A septum's traversals, the forks through it, the patches that carry its offset, its driven
    traversals' field and its knife (see the module)."""
    draft = builder.build()
    ring, ring_name = _traversal(septum.ring)
    offset_mm, side = 1e3 * abs(septum.offset), "outside" if septum.offset > 0 else "inside"
    source = f" ({septum.source})" if septum.source else ""
    roles = {"circulation": (ring, ring_name)}
    if septum.injection is not None:
        line, name = roles["injection"] = _traversal(septum.injection)
        e2 = draft.placement(name, branch=line).element.BendP.e2
        builder.connect_injection(line, ring, via=(name, ring_name), component=septum.name)
        injected = Frame((septum.offset, 0.0, 0.0), rotation_y(-e2))  # on the exit face, in the stored frame
        description = (
            f"The injected beam leaves the septum {offset_mm:g} mm {side} the stored orbit, on its exit "
            "face, "
            f"{1e3 * e2:g} mrad toward it{source}. From the injected orbit to the stored one."
        )
        _add_patch(builder, line, INJECTION_PATCH, injected.inverse(), description, after=name)
    if septum.extraction is not None:
        line, name = roles["extraction"] = _traversal(septum.extraction)
        e1 = draft.placement(name, branch=line).element.BendP.e1
        builder.share(septum.name, {"circulation": (ring, ring_name), "extraction": (line, name)})
        extracted = Frame((septum.offset, 0.0, 0.0), rotation_y(e1))  # on the entrance face
        description = (
            f"The extracted beam enters the septum {offset_mm:g} mm {side} the stored orbit, on its entrance "
            f"face, {1e3 * e1:g} mrad away from it{source}. From the stored orbit to the extracted one."
        )
        _add_patch(builder, line, EXTRACTION_PATCH, extracted, description, before=name)
        builder.add_fork(ring, line, to=EXTRACTION_PATCH, before=ring_name)
    draft = builder.build()
    for role in septum.driven:
        if role not in roles:
            raise ValueError(
                f"{IMPORT_FILE}: septum {septum.name} drives {role}, which it has no traversal for"
            )
        placed = draft.placement(roles[role][1], branch=roles[role][0])
        builder.update_element(
            placed.definition.id,
            MagneticMultipoleP={"Kn0": placed.element.BendP.angle_ref / placed.length},
            BendP={"Kn0_from_g_ref": False},
        )
    if septum.knife is not None:
        # One plate: the stored beam's side limits x at its inner face; the lines' beams, on their side
        # of its other face, in their own coordinates.
        inner, outer = septum.knife.inner, septum.knife.inner + septum.knife.thickness
        sign = 1.0 if septum.offset > 0 else -1.0
        line_side = round(sign * outer - septum.offset, 12)
        stored = {"x_max": inner} if sign > 0 else {"x_min": -inner}
        lines = {"x_min": line_side} if sign > 0 else {"x_max": line_side}
        knife = {"shape": "RECTANGULAR", "thickness": septum.knife.thickness}
        apertures = [(roles["circulation"], stored, "BOTH_ENDS")]
        if "injection" in roles:
            apertures.append((roles["injection"], lines, "EXIT_END"))
        if "extraction" in roles:
            apertures.append((roles["extraction"], lines, "ENTRANCE_END"))
        for (branch, name), limit, location in apertures:
            definition = draft.placement(name, branch=branch).definition.id
            builder.update_element(definition, ApertureP={**knife, **limit, "location": location})


def _add_patch(
    builder: LatticeBuilder, branch: str, name: str, frame: Frame, description: str, **where
) -> None:
    definition = builder.define(
        f"{branch}.{name}", ElementKind.PATCH, PatchP=_patch(frame), MetaP={"description": description}
    )
    builder.insert(branch, definition, name=name, **where)


def _patch(frame: Frame) -> dict[str, float]:
    """PatchP of a patch from a frame to ``frame`` (given in it), turned about y only."""
    theta, phi, psi = frame.angles
    if abs(phi) > 1e-15 or abs(psi) > 1e-15:
        raise ValueError(f"a patch turned about x or z as well: {frame}")
    return {"x_offset": frame.r[0], "y_offset": frame.r[1], "z_offset": frame.r[2], "y_rot": theta}


def _cut_after(builder: LatticeBuilder, branch: str, occurrence: str) -> None:
    """Remove everything after ``occurrence``."""
    placements = builder.build().layout(branch).placements
    index = _index(placements, branch, occurrence)
    for placed in placements[index + 1 :]:
        builder.remove(placed.id)


def _cut_through(builder: LatticeBuilder, branch: str, occurrence: str) -> None:
    """Remove everything between the BeginningEle and ``occurrence``, inclusive."""
    placements = builder.build().layout(branch).placements
    index = _index(placements, branch, occurrence)
    for placed in placements[1 : index + 1]:
        builder.remove(placed.id)


def _index(placements, branch: str, occurrence: str) -> int:
    index = next((i for i, p in enumerate(placements) if p.name == occurrence), None)
    if index is None:
        raise ValueError(f"{IMPORT_FILE}: {branch} has no {occurrence!r} to cut at")
    return index


def _marker_after(lattice: Lattice, branch: str, definition: str) -> str:
    """Name of the marker right after the one placement of ``definition`` in ``branch``."""
    placements = lattice.layout(branch).placements
    indices = [i for i, p in enumerate(placements) if p.definition.name == definition]
    if len(indices) != 1:
        raise ValueError(f"{branch} places {definition!r} {len(indices)} times; expected once")
    following = placements[indices[0] + 1]
    if following.kind is not ElementKind.MARKER:
        raise ValueError(
            f"{branch}: {following.name} after {definition!r} is a {following.kind.value}, not a marker"
        )
    return following.name


def _drop_unplaced(builder: LatticeBuilder) -> None:
    lattice = builder.build()
    placed = {o.element for b in lattice.branches for o in b.occurrences}
    for element in lattice.elements:
        if element.id not in placed:
            builder.remove_element(element.id)


def _bmad_beginning(path: Path) -> dict:
    """TwissP and FloorP from the BEGINNING[...] lines of a Bmad file."""
    values = {
        key.lower(): float(value)
        for key, value in re.findall(r"^\s*BEGINNING\[(\w+)\]\s*=\s*(\S+)", path.read_text(), re.MULTILINE)
    }
    twiss_keys = ("beta_a", "alpha_a", "beta_b", "alpha_b", "eta_x", "etap_x", "eta_y", "etap_y")
    twiss = {key: values[key] for key in twiss_keys if key in values}
    floor_keys = (("x_position", "x"), ("y_position", "y"), ("z_position", "z"), ("theta_position", "theta"))
    floor = {target: values[source] for source, target in floor_keys if source in values}
    return {"TwissP": twiss, **({"FloorP": floor} if floor else {})}


def _preinjector(designs: Path, recipe: Recipe):
    from .preinjector import build_preinjector

    return build_preinjector(designs, recipe.preinjector, recipe.name)
